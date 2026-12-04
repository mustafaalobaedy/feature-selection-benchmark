# Paper build tools

Scripts used to produce the tables, references, diagrams and Word copy of the manuscript.
The manuscript text itself (LaTeX/PDF/Word) is not included while the paper is under review.

| Script | Purpose |
|---|---|
| `tables/make_tables.py` | LaTeX tables from `Results/` (datasets, methods, main results, recovery, meta-features) |
| `references/build_bib.py` | Builds `references.bib` from Crossref metadata (every DOI resolved and title checked) |
| `references/bibtools.py` | Parses the .bib, formats SAGE Vancouver references, writes `references.ris` |
| `manuscript/latex_math_omml.py` | Converts LaTeX math to native Word (OMML) equations |
| `manuscript/build_docx.py` | Builds the Word copy from `main.tex` (needs the manuscript source) |
| `figures/build_diagrams.js` | Editable study-design diagram (PowerPoint, pptxgenjs) |
| `graphical_abstract/build_ga.js` | Editable graphical abstract (PowerPoint, pptxgenjs) |
