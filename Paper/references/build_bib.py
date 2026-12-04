"""Build references.bib from Crossref metadata (every DOI is resolved and its title checked).
Entries without a DOI (JMLR, NeurIPS, classic statistics) are added manually from MANUAL and their URL is checked.
Output: references.bib, verification_report.md
Author: Mustafa Muwafak Alobaedy
"""
import json, re, os, time, urllib.request, html

HERE = os.path.dirname(os.path.abspath(__file__))
UA = {"User-Agent": "fs-benchmark/1.0 (reference verification)"}

# key, DOI, expected title fragment
DOIS = [
    # surveys / benchmarks
    ("chandrashekar2014", "10.1016/j.compeleceng.2013.11.024", "survey on feature selection methods"),
    ("li2017feature", "10.1145/3136625", "feature selection: a data perspective"),
    ("boloncanedo2013", "10.1007/s10115-012-0487-8", "review of feature selection methods on synthetic data"),
    ("bommert2020", "10.1016/j.csda.2019.106839", "benchmark for filter methods"),
    ("bommert2022", "10.1093/bib/bbab354", "benchmark of filter methods"),
    ("xue2016survey", "10.1109/TEVC.2015.2504420", "survey on evolutionary computation approaches to feature selection"),
    ("kohavi1997", "10.1016/S0004-3702(97)00043-X", "wrappers for feature subset selection"),
    ("saeys2007", "10.1093/bioinformatics/btm344", "review of feature selection techniques in bioinformatics"),
    ("cai2018", "10.1016/j.neucom.2017.11.077", "feature selection in machine learning"),
    ("theng2024", "10.1007/s10115-023-02010-5", "survey of more than two decades"),
    ("hua2009", "10.1016/j.patcog.2008.08.001", "performance of feature-selection methods"),
    ("cherepanova2023", "10.52202/075280-1818", "performance-driven benchmark for feature selection"),
    ("agrawal2021", "10.1109/ACCESS.2021.3056407", "metaheuristic algorithms on feature selection"),
    ("dokeroglu2022", "10.1016/j.neucom.2022.04.083", "comprehensive survey on recent metaheuristics"),
    ("nguyen2020swarm", "10.1016/j.swevo.2020.100663", "swarm intelligence approaches to feature selection"),
    ("khaire2022", "10.1016/j.jksuci.2019.06.012", "stability of feature selection algorithm"),
    ("kalousis2007", "10.1007/s10115-006-0040-8", "stability of feature selection algorithms"),
    ("ambroise2002", "10.1073/pnas.102102699", "selection bias in gene extraction"),
    ("kapoor2023", "10.1016/j.patter.2023.100804", "leakage and the reproducibility crisis"),
    ("urbanowicz2018review", "10.1016/j.jbi.2018.07.014", "relief-based feature selection"),
    ("urbanowicz2018bench", "10.1016/j.jbi.2018.07.015", "benchmarking relief-based"),
    # filter methods
    ("peng2005", "10.1109/TPAMI.2005.159", "mutual information"),
    ("ding2005", "10.1142/S0219720005001004", "minimum redundancy feature selection"),
    ("kononenko1994", "10.1007/3-540-57868-4_57", "estimating attributes"),
    ("robnik2003", "10.1023/A:1025667309714", "theoretical and empirical analysis of relieff"),
    ("kraskov2004", "10.1103/PhysRevE.69.066138", "estimating mutual information"),
    ("ross2014", "10.1371/journal.pone.0087357", "mutual information between discrete and continuous"),
    # embedded
    ("tibshirani1996", "10.1111/j.2517-6161.1996.tb02080.x", "regression shrinkage and selection"),
    ("zou2005", "10.1111/j.1467-9868.2005.00503.x", "regularization and variable selection"),
    ("breiman2001", "10.1023/A:1010933404324", "random forests"),
    ("strobl2007", "10.1186/1471-2105-8-25", "bias in random forest variable importance"),
    ("altmann2010", "10.1093/bioinformatics/btq134", "permutation importance"),
    ("lundberg2020", "10.1038/s42256-019-0138-9", "from local explanations to global understanding"),
    # wrappers
    ("guyon2002", "10.1023/A:1012487302797", "gene selection for cancer classification"),
    ("kursa2010", "10.18637/jss.v036.i11", "feature selection with the boruta package"),
    ("whitney1971", "10.1109/T-C.1971.223410", "direct method of nonparametric measurement selection"),
    ("pudil1994", "10.1016/0167-8655(94)90127-9", "floating search methods"),
    # metaheuristics
    ("yang1998", "10.1109/5254.671091", "feature subset selection using a genetic algorithm"),
    ("kennedy1997", "10.1109/ICSMC.1997.637339", "discrete binary version of the particle swarm"),
    ("mirjalili2014gwo", "10.1016/j.advengsoft.2013.12.007", "grey wolf optimizer"),
    ("emary2016", "10.1016/j.neucom.2015.06.083", "binary grey wolf optimization"),
    ("mirjalili2016woa", "10.1016/j.advengsoft.2016.01.008", "whale optimization algorithm"),
    ("mafarja2018", "10.1016/j.asoc.2017.11.006", "whale optimization approaches for wrapper feature selection"),
    ("dorigo1997", "10.1109/4235.585892", "ant colony system"),
    ("kashef2015", "10.1016/j.neucom.2014.06.067", "advanced aco algorithm for feature subset selection"),
    ("mirjalili2013transfer", "10.1016/j.swevo.2012.09.002", "s-shaped versus v-shaped transfer functions"),
    ("wolpert1997", "10.1109/4235.585893", "no free lunch theorems for optimization"),
    ("sorensen2015", "10.1111/itor.12001", "metaheuristics"),
    ("camacho2023", "10.1111/itor.13176", "exposing the grey wolf"),
    # data
    ("romano2022", "10.1093/bioinformatics/btab727", "pmlb v1.0"),
    ("olson2017", "10.1186/s13040-017-0154-4", "pmlb"),
    ("alon1999", "10.1073/pnas.96.12.6745", "broad patterns of gene expression"),
    ("golub1999", "10.1126/science.286.5439.531", "molecular classification of cancer"),
    # evaluation / statistics
    ("brodersen2010", "10.1109/ICPR.2010.764", "balanced accuracy"),
    ("chicco2020", "10.1186/s12864-019-6413-7", "advantages of the matthews correlation coefficient"),
    ("friedman1937", "10.1080/01621459.1937.10503522", "use of ranks"),
    ("wilcoxon1945", "10.2307/3001968", "individual comparisons by ranking methods"),
    ("cover1967", "10.1109/TIT.1967.1053964", "nearest neighbor pattern classification"),
    ("cortes1995", "10.1007/BF00994018", "support-vector networks"),
    # self-citations (Scopus counts to be confirmed < 40)
    ("alobaedy2025bench", "10.1109/ICSET65917.2025.11283672", "performance benchmarking of classic classification"),
    ("alobaedy2017ants", "10.1109/ICoICT.2017.8074653", "number of ants"),
    ("alobaedy2014hybrid", "10.1109/ComComAp.2014.7017200", "hybrid acs and ga"),
]

MANUAL = {
    "guyon2003": ("article", dict(author="Guyon, Isabelle and Elisseeff, Andr{\\'e}", title="An introduction to variable and feature selection",
                  journal="Journal of Machine Learning Research", volume="3", pages="1157--1182", year="2003"),
                  "https://www.jmlr.org/papers/v3/guyon03a.html"),
    "nogueira2018": ("article", dict(author="Nogueira, Sarah and Sechidis, Konstantinos and Brown, Gavin",
                  title="On the stability of feature selection algorithms", journal="Journal of Machine Learning Research",
                  volume="18", number="174", pages="1--54", year="2018"), "https://jmlr.org/papers/v18/17-514.html"),
    "demsar2006": ("article", dict(author="Dem{\\v{s}}ar, Janez", title="Statistical comparisons of classifiers over multiple data sets",
                  journal="Journal of Machine Learning Research", volume="7", pages="1--30", year="2006"),
                  "https://www.jmlr.org/papers/v7/demsar06a.html"),
    "benavoli2016": ("article", dict(author="Benavoli, Alessio and Corani, Giorgio and Mangili, Francesca",
                  title="Should we really use post-hoc tests based on mean-ranks?", journal="Journal of Machine Learning Research",
                  volume="17", number="5", pages="1--10", year="2016"), "https://jmlr.org/papers/v17/benavoli16a.html"),
    "pedregosa2011": ("article", dict(author="Pedregosa, Fabian and Varoquaux, Ga{\\\"e}l and Gramfort, Alexandre and Michel, Vincent and Thirion, Bertrand and Grisel, Olivier and others",
                  title="Scikit-learn: Machine learning in {P}ython", journal="Journal of Machine Learning Research",
                  volume="12", pages="2825--2830", year="2011"), "https://jmlr.org/papers/v12/pedregosa11a.html"),
    "ke2017": ("inproceedings", dict(author="Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan",
                  title="{LightGBM}: A highly efficient gradient boosting decision tree", booktitle="Advances in Neural Information Processing Systems 30",
                  pages="3146--3154", year="2017"), "https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree"),
    "lundberg2017": ("inproceedings", dict(author="Lundberg, Scott M. and Lee, Su-In", title="A unified approach to interpreting model predictions",
                  booktitle="Advances in Neural Information Processing Systems 30", pages="4765--4774", year="2017"),
                  "https://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions"),
    "guyon2004challenge": ("inproceedings", dict(author="Guyon, Isabelle and Gunn, Steve and Ben-Hur, Asa and Dror, Gideon",
                  title="Result analysis of the {NIPS} 2003 feature selection challenge", booktitle="Advances in Neural Information Processing Systems 17",
                  pages="545--552", year="2004"), "https://papers.nips.cc/paper/2728-result-analysis-of-the-nips-2003-feature-selection-challenge"),
    "holm1979": ("article", dict(author="Holm, Sture", title="A simple sequentially rejective multiple test procedure",
                  journal="Scandinavian Journal of Statistics", volume="6", number="2", pages="65--70", year="1979"),
                  "https://www.jstor.org/stable/4615733"),
}


TITLE_FIX = {"li2017feature": "Feature selection: A data perspective",
             "kursa2010": "Feature selection with the {Boruta} package"}
YEAR_FIX = {"kennedy1997": 1997}


PROPER = {"Matthews", "Python"}


def protect(t):
    """Brace acronyms/proper nouns so SageV sentence-casing keeps them; fix ALL-CAPS titles."""
    if t.upper() == t and re.search("[A-Z]{4}", t):
        t = t.capitalize()
    out = []
    for tok in re.split(r"(\s+)", t):
        core = re.sub(r"[^\w\-]", "", tok)
        if tok.startswith("{") or not core:
            out.append(tok); continue
        need = (any(len(re.findall("[A-Z]", q)) >= 2 for q in core.split("-")) or re.match(r"[A-Z]-", core) or (re.search("[A-Z]", core) and re.search(r"\d", core))
                or core in PROPER)
        if need and "{" not in tok:
            tok = tok.replace(core, "{" + core + "}", 1)
        out.append(tok)
    return "".join(out)

def get(url, accept=None):
    h = dict(UA)
    if accept:
        h["Accept"] = accept
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 405, 429, 503) and attempt < 3:
                time.sleep(2 + 2 * attempt); continue
            return e.code, b""
        except Exception:
            time.sleep(2 + 2 * attempt)
    return 0, b""


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", html.unescape(re.sub(r"<[^>]+>", "", s)).lower().replace("-", " "))


def tex(s):
    s = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s))).strip()
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def crossref_entry(key, doi, frag):
    st, body = get(f"https://api.crossref.org/works/{doi}")
    if st != 200:
        return None, f"FAIL {st}"
    m = json.loads(body)["message"]
    title = TITLE_FIX.get(key, (m.get("title") or [""])[0])
    ok = norm(frag) in norm(title)
    typ = m.get("type")
    nc = lambda x: x.title() if x.isupper() else x  # Crossref sometimes returns ALL-CAPS names
    authors = " and ".join(f"{nc(a.get('family', ''))}, {nc(a.get('given', ''))}".strip(", ") for a in m.get("author", []))
    year = None
    for fld in ("published-print", "published-online", "issued", "created"):
        dp = (m.get(fld) or {}).get("date-parts", [[None]])[0][0]
        if dp:
            year = dp; break
    year = YEAR_FIX.get(key, year)
    f = dict(author=tex(authors), title=protect(tex(title)), year=str(year), doi=doi)
    cont = tex((m.get("container-title") or [""])[0])
    if typ == "journal-article":
        et = "article"; f["journal"] = cont
        for k in ("volume", "issue", "page"):
            if m.get(k):
                f[{"issue": "number", "page": "pages"}.get(k, k)] = m[k].replace("-", "--") if k == "page" else m[k]
        if "pages" not in f and m.get("article-number"):
            f["pages"] = m["article-number"]
    elif typ in ("proceedings-article", "book-chapter"):
        et = "inproceedings"; f["booktitle"] = cont
        if m.get("page"):
            f["pages"] = m["page"].replace("-", "--")
        if m.get("publisher"):
            f["publisher"] = tex(m["publisher"])
    else:
        et = "misc"; f["howpublished"] = cont
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in f.items())
    cites = m.get("is-referenced-by-count")
    return f"@{et}{{{key},\n{body}\n}}\n", f"{'OK' if ok else 'TITLE MISMATCH'} | {year} | {title[:80]} | Crossref cites={cites}"


def main():
    entries, report = [], ["| Key | DOI / URL | Status | Year | Title (Crossref) | Crossref cites |", "|---|---|---|---|---|---|"]
    for key, doi, frag in DOIS:
        e, msg = crossref_entry(key, doi, frag)
        if e:
            entries.append(e)
        parts = msg.split(" | ")
        report.append(f"| {key} | {doi} | " + " | ".join(parts + [""] * (4 - len(parts))) + " |")
        time.sleep(0.3)
    for key, (et, f, url) in MANUAL.items():
        st, _ = get(url)
        f = dict(f); f["url"] = url
        body = ",\n".join(f"  {k} = {{{v}}}" for k, v in f.items())
        entries.append(f"@{et}{{{key},\n{body}\n}}\n")
        report.append(f"| {key} | {url} | {'URL OK' if st == 200 else f'URL HTTP {st} (check manually)'} | {f['year']} | {f['title']} | |")
    with open(os.path.join(HERE, "references.bib"), "w") as fh:
        fh.write("% Generated by build_bib.py from Crossref metadata. Author: Mustafa Muwafak Alobaedy\n\n" + "\n".join(entries))
    with open(os.path.join(HERE, "verification_report.md"), "w") as fh:
        fh.write("# Reference verification report\n\n" + "\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
