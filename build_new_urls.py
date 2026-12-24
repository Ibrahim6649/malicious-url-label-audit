"""Builds the set of new URLs for new_url_test.py. No URL is opened; the lists are read as text only.

Usage: python build_new_urls.py malicious_phish.csv <openphish_history.txt> <folder_of_link_lists> <out.csv>
Phishing:  OpenPhish community feed, all versions in its public Git history (academic, non-commercial use only;
           its terms do not allow the list to be shared, so it is not included here):
           git log --reverse --format='@@%cI' -p --unified=0 -- feed.txt > openphish_history.txt
Benign:    pages = links in curated GitHub lists (free-programming-books and "awesome" lists);
           sites = websites in the Citizen Lab test lists (categories in KEEP).
Every address (URL without scheme and "www") is kept once; addresses in the Kaggle file are removed.
"""
import csv, glob, os, re, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
P = r"(?i)^\s*(https?://)?(www\.)?"
KEEP = {"NEWS", "GOVT", "ECON", "ENV", "CULTR", "IGO", "COMT", "SRCH", "COMM"}
kaggle, hist, folder, out = sys.argv[1:5]
rows, day = [], None
for line in open(hist, encoding="utf-8", errors="replace"):
    if line.startswith("@@20"):
        day = line[2:12]
    elif line.startswith("+http"):
        rows.append((line[1:].strip(), "phishing", "openphish", day))
link = re.compile(r"\]\(\s*<?(https?://[^\s<>\"]+?)>?\s*(?:\"[^\"]*\")?\)")
for repo in sorted(os.listdir(folder)):
    if "Hacking" in repo:  # may link to malicious samples
        continue
    if repo == "citizenlab_test-lists":
        for f in sorted(glob.glob(f"{folder}/{repo}/lists/*.csv")):
            for r in csv.DictReader(open(f, encoding="utf-8", errors="replace")):
                if (r.get("category_code") or "").strip() in KEEP and (r.get("url") or "").startswith("http"):
                    rows.append((r["url"].strip(), "benign", "sites", ""))
    else:
        for f in glob.glob(f"{folder}/{repo}/**/*.md", recursive=True):
            for u in link.findall(open(f, encoding="utf-8", errors="replace").read()):
                if "shields.io" not in u and "badge" not in u.lower():
                    rows.append((u, "benign", "pages", ""))
d = pd.DataFrame(rows, columns=["url", "type", "source", "first_seen"])
d["address"] = d.url.str.replace(P, "", regex=True).str.rstrip("/")
d = d.drop_duplicates("address")
old = set(pd.read_csv(kaggle).url.astype(str).str.replace(P, "", regex=True).str.rstrip("/"))
known = d.address.isin(old)
print("removed because already in the Kaggle file:", d[known].source.value_counts().to_dict())
d = d[~known]
d.drop(columns="address").to_csv(out, index=False)
print(d.source.value_counts().to_dict(), d[d.type == "phishing"].first_seen.str[:7].value_counts().sort_index().to_dict())
