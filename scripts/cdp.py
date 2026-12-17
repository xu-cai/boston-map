"""Tiny Chrome DevTools Protocol client (stdlib only) for page testing.
usage: python3 cdp.py URL OUT.png [js-to-eval-after-load] [wait_s] [width] [height]
"""
import base64, json, os, socket, subprocess, sys, time, urllib.request

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


class WS:
    def __init__(self, url):
        host, rest = url[5:].split("/", 1)
        h, p = host.split(":")
        self.s = socket.create_connection((h, int(p)))
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.send(f"GET /{rest} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.s.recv(4096)
        self.buf = buf.split(b"\r\n\r\n", 1)[1]
        self.id = 0

    def send(self, obj):
        data = json.dumps(obj).encode()
        hdr = bytearray([0x81])
        n = len(data)
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126); hdr += n.to_bytes(2, "big")
        else:
            hdr.append(0x80 | 127); hdr += n.to_bytes(8, "big")
        mask = os.urandom(4)
        self.s.send(bytes(hdr) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def _read(self, n):
        while len(self.buf) < n:
            self.buf += self.s.recv(1 << 20)
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv(self):
        msg = b""
        while True:
            b0, b1 = self._read(2)
            n = b1 & 0x7F
            if n == 126:
                n = int.from_bytes(self._read(2), "big")
            elif n == 127:
                n = int.from_bytes(self._read(8), "big")
            msg += self._read(n)
            if b0 & 0x80:
                return json.loads(msg)

    def call(self, method, **params):
        self.id += 1
        self.send({"id": self.id, "method": method, "params": params})
        while True:
            m = self.recv()
            if m.get("id") == self.id:
                return m.get("result", m)
            if m.get("method") in ("Runtime.consoleAPICalled", "Runtime.exceptionThrown", "Log.entryAdded"):
                LOGS.append(m)


LOGS = []


def main():
    url, out = sys.argv[1], sys.argv[2]
    js = sys.argv[3] if len(sys.argv) > 3 else ""
    wait = float(sys.argv[4]) if len(sys.argv) > 4 else 8
    w, h = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (1400, 1000)
    port = int(os.environ.get("PORT", 9333))
    prof = "/private/tmp/claude-501/s/785346561227/scratchpad/chrome-prof"
    p = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={prof}", "--use-angle=swiftshader",
                          "--enable-unsafe-swiftshader", f"--window-size={w},{h}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json")); break
            except Exception:
                time.sleep(0.2)
        ws = WS(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"])
        ws.call("Runtime.enable"); ws.call("Log.enable")
        ws.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
        ws.call("Page.navigate", url=url)
        time.sleep(wait)
        if js:
            r = ws.call("Runtime.evaluate", expression=js, awaitPromise=True, returnByValue=True)
            print("EVAL:", json.dumps(r.get("result", r).get("value", r))[:3000])
            time.sleep(2)
        shot = ws.call("Page.captureScreenshot", format="png")
        open(out, "wb").write(base64.b64decode(shot["data"]))
        ws.call("Runtime.evaluate", expression="1")
        for m in LOGS:
            p_ = m["params"]
            if m["method"] == "Runtime.exceptionThrown":
                print("EXC:", p_["exceptionDetails"].get("exception", {}).get("description", p_["exceptionDetails"].get("text"))[:500])
            elif m["method"] == "Runtime.consoleAPICalled":
                print("CONSOLE:", p_["type"], " ".join(str(a.get("value", a.get("description", ""))) for a in p_["args"])[:300])
            else:
                print("LOG:", p_["entry"]["level"], p_["entry"]["text"][:300])
    finally:
        p.terminate()


if __name__ == "__main__":
    main()
