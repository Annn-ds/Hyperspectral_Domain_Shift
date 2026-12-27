"""Check the plan's references against Crossref (only bibliographic strings are sent)."""
import sys, json, re, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
# (as cited in the plan: first author, year, venue, volume, page/article, query)
R = [("Bhattarai",2026,"Front Plant Sci","17","2001033","Orobanche minor red clover hyperspectral Bhattarai Frontiers in Plant Science"),
("Caro",2022,"Nat Commun","13","4919","Generalization in quantum machine learning from few training data"),
("Thanasilp",2024,"Nat Commun","15","5200","Exponential concentration in quantum kernel methods"),
("Huang",2021,"Nat Commun","12","2631","Power of data in quantum machine learning"),
("Shaydulin",2022,"Phys Rev A","106","042407","Importance of kernel bandwidth in quantum machine learning"),
("Delilbasic",2026,"IEEE JSTARS","19","30237","Delilbasic quantum machine learning remote sensing IEEE Journal of Selected Topics in Applied Earth Observations"),
("Pesah",2021,"Phys Rev X","11","041011","Absence of barren plateaus in quantum convolutional neural networks"),
("Hur",2022,"Quantum Mach Intell","4","3","Quantum convolutional neural network for classical data classification"),
("Wu",2025,"Chin Phys B","34","070302","Chinese Physics B 34 070302 quantum"),
("Mari",2020,"Quantum","4","340","Transfer learning in hybrid classical-quantum neural networks"),
("Hubregtsen",2022,"Phys Rev A","106","042431","Training quantum embedding kernels on near-term quantum computers"),
("Nikzad-Langerodi",2018,"Anal Chem","90","6693","Domain-Invariant Partial-Least-Squares Regression"),
("Roger",2003,"Chemom Intell Lab Syst","66","191","EPO-PLS external parameter orthogonalisation of PLS application to temperature-independent measurement of sugar content of intact fruits"),
("Meyer",2021,"Methods Ecol Evol","12","1620","Predicting into unknown space? Estimating the area of applicability of spatial prediction models"),
("Barber",2021,"Ann Stat","49","486","Predictive inference with the jackknife+"),
("Saerens",2002,"Neural Comput","14","21","Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure"),
("Meinshausen",2010,"JRSS B","72","417","Stability selection"),
("Roberts",2017,"Ecography","40","913","Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure"),
("Ploton",2020,"Nat Commun","11","4540","Spatial validation reveals poor predictive performance of large-scale ecological mapping models"),
("Nadeau",2003,"Mach Learn","52","239","Inference for the Generalization Error"),
("Féret",2021,"Remote Sens Environ","252","112173","PROSPECT-PRO for estimating content of nitrogen-containing leaf proteins and other carbon-based constituents"),
("Wan",2021,"Remote Sens Environ","267","112724","PROSDM: Applicability of PROSPECT model coupled with spectral derivatives and similarity metrics to retrieve leaf biochemical traits from bidirectional reflectance"),
("Spafford",2021,"Remote Sens Environ","252","112176","Spectral subdomains and prior estimation of leaf structure improves PROSPECT inversion on reflectance or transmittance alone"),
("Afseth",2012,"Chemom Intell Lab Syst","117","92","Extended multiplicative signal correction in vibrational spectroscopy, a tutorial"),
("Zeaiter",2006,"Chemom Intell Lab Syst","80","227","Dynamic orthogonal projection. A new method to maintain the on-line robustness of multivariate calibrations"),
("Shin",2024,"Phys Rev Research","6","023218","Dequantizing quantum machine learning models using tensor networks"),
("Benavoli",2017,"JMLR","18","1","Time for a change: a tutorial for comparing multiple classifiers through Bayesian analysis"),
("Barber",2023,"Ann Stat","51","816","Conformal prediction beyond exchangeability"),
("Gil-Fuster",2024,"Nat Commun","15","2277","Understanding quantum machine learning also requires rethinking generalization"),
("Cerezo",2025,"Nat Commun","16","7907","Does provable absence of barren plateaus imply classical simulability?"),
("Flórez-Ablan",2025,"Quantum Sci Technol","","","On the similarity of bandwidth-tuned quantum kernels and classical kernels"),
("Pôças",2024,"Data","9","65","Spectral library of plant species from Montesinho Natural Park in Portugal"),
("Narimani",2025,"IFAC-PapersOnLine","","","Phelipanche ramosa tomato leaf hyperspectral early detection broomrape Narimani"),
("Roger",2020,"Chemom Intell Lab Syst","","","Sequential preprocessing through ORThogonalization (SPORT) and its application to near infrared spectroscopy"),
("Mishra",2021,"Chemom Intell Lab Syst","","","Parallel pre-processing through orthogonalization (PORTO) and its application to near-infrared spectroscopy"),
("Pomerantsev",2014,"J Chemom","28","","Concept and role of extreme objects in PCA/SIMCA"),
("Lins",2007,"","","","Orobanche minor red clover biomass allocation Lins parasitism"),
("Hollmann",2025,"Nature","637","319","Accurate predictions on small data with a tabular foundation model")]
nrm = lambda s: re.sub(r"[^a-z]", "", (s or "").lower().replace("é", "e").replace("ô", "o").replace("ç", "c").replace("ó", "o"))
def one(r):
    a, y, v, vol, pg, q = r
    u = "https://api.crossref.org/works?rows=5&select=DOI,title,author,issued,container-title,volume,page,article-number&query.bibliographic=" + urllib.parse.quote(q + " " + a)
    for k in range(6):
        try:
            it = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "citation-check/1.0"}), timeout=30))["message"]["items"]; break
        except Exception: time.sleep(3 * (k + 1)); it = []
    def sc(x):
        t = nrm((x.get("title") or [""])[0]); return 3 * (nrm(q)[:30] in t or t[:30] in nrm(q)) + any(nrm(a) == nrm(z.get("family")) for z in x.get("author", []))+ (vol != "" and x.get("volume") == vol)
    if not it: return dict(cited=f"{a} {y} {v} {vol}:{pg}", status="no answer")
    x = max(it, key=sc); s = sc(x); g = lambda k: x.get(k) or ""
    p = str(g("article-number") or g("page"))
    ok = s >= 4; okv = vol == "" or g("volume") == vol; okp = pg == "" or p.split("-")[0].lstrip("0") == pg.lstrip("0") or pg in p or pg in x["DOI"]
    yr = x["issued"]["date-parts"][0][0]
    return dict(cited=f"{a} {y} {v} {vol}:{pg}", status="match" if ok and okv and okp and abs((yr or 0) - y) <= 1 else "title found, details differ" if ok else "not confirmed", found_title=(x.get("title") or [""])[0][:110], found_year=yr, found_vol=g("volume"), found_page=p, doi=x["DOI"])
with ThreadPoolExecutor(2) as ex: d = pd.DataFrame(ex.map(one, R))
# checked by hand through the DOI
H = {"Bhattarai 2026": ("match", "found by title; volume and article number agree"), "Wu 2025": ("match", "volume and article number agree; query had no title"),
     "Meyer 2021": ("match", "10.1111/2041-210X.13650: 12, 1620-1633"), "Wan 2021": ("WRONG in the plan", "PROSDM is article 112761; 112724 is a different paper (winter wheat chlorophyll)"),
     "Benavoli 2017": ("not checked", "JMLR is not indexed by Crossref"), "Narimani 2025": ("match", "title found; the plan gave no volume"), "Delilbasic 2026": ("not confirmed", ""), "Lins 2007": ("not confirmed", "")}
for k, (s, n) in H.items(): m = d.cited.str.startswith(k); d.loc[m, "status"], d.loc[m, "note"] = s, n
d.to_csv(Path(__file__).parent / "results/tables/citation_audit.csv", index=False)
print(d.status.value_counts().to_string()); print(d[d.status != "match"].to_string())
