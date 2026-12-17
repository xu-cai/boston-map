"""Find a Wikipedia article + lead image for each curated place; record Commons license/author.
Writes raw/wiki/match.json (review it) ; with --download saves docs/img/<id>.jpg (800 px)."""
import json, os, sys, time, urllib.parse, urllib.request, re, html
sys.path.insert(0, "scripts"); from places import P
UA = {"User-Agent": "boston-tourist-map-builder/1.0 (open-data map project)"}
def get(u):
    for k in range(7):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u.replace("|", "%7C"), headers=UA), timeout=30))
        except Exception as e: print("  retry", k, e, file=sys.stderr); time.sleep(3 + 5 * k)
    raise RuntimeError(u)
W = "https://en.wikipedia.org/w/api.php?format=json&formatversion=2&"
OVR = {"Boston Latin School site & Franklin statue": "Statue of Benjamin Franklin (Boston)", "Boston Massacre Site": "Boston Massacre",
  "Make Way for Ducklings": "Make Way for Ducklings", "Hatch Memorial Shell": "Hatch Shell", "Rowes Wharf arch": "Rowes Wharf",
  "View Boston (Prudential Tower)": "Prudential Tower", "200 Clarendon (John Hancock Tower)": "200 Clarendon Street", "Mapparium (Mary Baker Eddy Library)": "Mapparium",
  "Hanover Street (North End)": "Hanover Street (Boston)", "Mike's Pastry": "Mike's Pastry", "Chinatown Gate": "Chinatown, Boston", "Eataly Boston": "Prudential Center",
  "Legal Sea Foods Harborside": "Seaport District", "SoWa Open Market": "South End, Boston", "Boston Opera House & Theatre District": "Boston Opera House (1980)",
  "Boston Marathon finish line": "Boston Marathon", "Cheers (Bull & Finch Pub)": "Cheers Beacon Hill", "Boston Common Visitor Center": "Boston Common",
  "Faneuil Hall Visitor Center (NPS)": "Boston National Historical Park", "Piers Park (East Boston)": "East Boston", "MIT Great Dome & Killian Court": "Great Dome (MIT)",
  "Castle Island & Fort Independence": "Fort Independence (Massachusetts)", "King's Chapel and Burying Ground": "King's Chapel", "Boston Public Library (Central)": "Boston Public Library, McKim Building",
  "Museum of African American History": "African Meeting House", "Robert Gould Shaw / 54th Regiment Memorial": "Robert Gould Shaw Memorial", "Neptune Oyster": "North End, Boston",
  "Boston Common": "Boston Common", "Old South Church": "Old South Church", "Trinity Church": "Trinity Church (Boston)", "Fan Pier": "Fan Pier", "Long Wharf": "Long Wharf (Boston)",
  "Symphony Hall": "Symphony Hall, Boston", "Custom House Tower": "Custom House Tower", "Boston Children's Museum": "Boston Children's Museum", "Harvard Square": "Harvard Square",
  "Copley Square": "Copley Square", "Newbury Street": "Newbury Street", "Stata Center": "Ray and Maria Stata Center", "Spectacle Island": "Spectacle Island (Massachusetts)",
  "North Point Park": "North Point Park", "Christopher Columbus Waterfront Park": "Christopher Columbus Waterfront Park", "South Station": "South Station", "North Station": "North Station",
  "Logan International Airport": "Logan International Airport", "Quincy Market": "Quincy Market", "Charles River Esplanade": "Charles River Esplanade", "Boston Public Garden": "Public Garden (Boston)",
  "Commonwealth Avenue Mall": "Commonwealth Avenue (Boston)", "Rose Kennedy Greenway": "Rose Kennedy Greenway", "Acorn Street": "Acorn Street", "Louisburg Square": "Louisburg Square",
  "Union Oyster House": "Union Oyster House", "Boston Public Market": "Boston Public Market", "Old North Church": "Old North Church", "Faneuil Hall": "Faneuil Hall", "Old State House": "Old State House (Boston)",
  "Park Street Church": "Park Street Church", "Massachusetts State House": "Massachusetts State House", "Old Corner Bookstore": "Old Corner Bookstore", "TD Garden": "TD Garden", "Fenway Park": "Fenway Park",
  "Harvard Yard": "Harvard Yard", "Longfellow House": "Longfellow House–Washington's Headquarters National Historic Site", "Leonard P. Zakim Bridge": "Leonard P. Zakim Bunker Hill Memorial Bridge",
  "Museum of Fine Arts": "Museum of Fine Arts, Boston", "Museum of Science": "Museum of Science (Boston)", "Institute of Contemporary Art": "Institute of Contemporary Art, Boston",
  "Boston Tea Party Ships & Museum": "Boston Tea Party Ships and Museum", "MIT Museum": "MIT Museum", "Harvard Art Museums": "Harvard Art Museums", "Arnold Arboretum": "Arnold Arboretum",
  "Jamaica Pond": "Jamaica Pond", "Franklin Park Zoo": "Franklin Park Zoo", "Back Bay Fens": "Back Bay Fens", "Mount Auburn Cemetery": "Mount Auburn Cemetery", "Boston Athenaeum": "Boston Athenaeum",
  "Charlestown Navy Yard": "Charlestown Navy Yard", "USS Constitution Museum": "USS Constitution Museum", "Harvard Museum of Natural History": "Harvard Museum of Natural History",
  "JFK Presidential Library and Museum": "John F. Kennedy Presidential Library and Museum", "Isabella Stewart Gardner Museum": "Isabella Stewart Gardner Museum", "New England Aquarium": "New England Aquarium",
  "Granary Burying Ground": "Granary Burying Ground", "Old South Meeting House": "Old South Meeting House", "Paul Revere House": "Paul Revere House", "Copp's Hill Burying Ground": "Copp's Hill Burying Ground",
  "USS Constitution": "USS Constitution", "Bunker Hill Monument": "Bunker Hill Monument"}
def strip(s): return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()
out = {}
want = {i: OVR[p["n"]] for i, p in enumerate(P) if p["n"] in OVR}
pages = {}
titles = sorted(set(want.values()))
for k in range(0, len(titles), 20):
    q = "|".join(titles[k:k + 20])
    d = get(W + "action=query&prop=pageimages|extracts|info&inprop=url&exintro=1&explaintext=1&exsentences=2&exlimit=20&piprop=name&redirects=1&titles=" + urllib.parse.quote(q))
    rd = {r["from"]: r["to"] for r in d["query"].get("redirects", [])} | {r["from"]: r["to"] for r in d["query"].get("normalized", [])}
    for pg in d["query"]["pages"]: pages[pg["title"]] = pg
    for t in titles[k:k + 20]:
        tt = rd.get(t, t); tt = rd.get(tt, tt)
        if tt in pages: pages[t] = pages[tt]
    time.sleep(2)
files = sorted({pg["pageimage"] for pg in pages.values() if "pageimage" in pg})
info = {}
for k in range(0, len(files), 20):
    q = "|".join("File:" + f for f in files[k:k + 20])
    d = get("https://commons.wikimedia.org/w/api.php?format=json&formatversion=2&action=query&prop=imageinfo&iiprop=url|extmetadata&iiurlwidth=900&titles=" + urllib.parse.quote(q))
    nm = {n["to"]: n["from"] for n in d["query"].get("normalized", [])}
    for pi in d["query"]["pages"]:
        if "imageinfo" in pi: info[pi["title"][5:].replace(" ", "_")] = pi["imageinfo"][0]
    time.sleep(2)
DROP = {"Museum of Science", "Piers Park (East Boston)", "Legal Sea Foods Harborside"}
for i, t in want.items():
    if P[i]["n"] in DROP: continue
    pg = pages.get(t)
    if not pg or "pageimage" not in pg: print("NO IMAGE", P[i]["n"], t); continue
    fn = pg["pageimage"]; im = info.get(fn)
    if not im: print("NOT ON COMMONS", P[i]["n"], fn); continue
    md = im.get("extmetadata", {}); lic = strip(md.get("LicenseShortName", {}).get("value"))
    if not re.search(r"CC|Public domain|PD|GFDL|No restrictions", lic, re.I): print("LICENSE?", P[i]["n"], lic); continue
    out[i] = dict(title=pg["title"], wiki=pg["fullurl"], file=fn, thumb=im["thumburl"], page=im["descriptionurl"], lic=lic,
                  artist=strip(md.get("Artist", {}).get("value"))[:80], extract=pg.get("extract", "")[:400])
    print(i, P[i]["n"], "->", pg["title"], "|", fn, "|", lic)
json.dump(out, open("raw/wiki/match.json", "w"), indent=1, ensure_ascii=False)
if "--download" in sys.argv:
    os.makedirs("docs/img", exist_ok=True)
    for i, m in out.items():
        f = f"docs/img/{i}.jpg"
        if os.path.exists(f): continue
        for k in range(4):
            try: open(f, "wb").write(urllib.request.urlopen(urllib.request.Request(m["thumb"], headers=UA), timeout=60).read()); break
            except Exception: time.sleep(3 + 5 * k)
        time.sleep(1.5)
