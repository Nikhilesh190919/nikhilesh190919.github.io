# nikhilesh190919.github.io

Portfolio site of Nikhilesh Reddy, AI/ML Engineer. Static files, no build step: GitHub Pages serves them as they are.

- `index.html`: the whole site (experience, open-source work, stack, education, contact)
- `assets/js/data.js`: 70 passages from the résumé and the project write-ups, each with a 2-D position from a t-SNE projection of its TF-IDF vector
- `assets/js/site.js`: the map, the in-browser BM25 search over those passages, and the four interactive figures
- `assets/css/site.css`: styles, including print styles
- `assets/fonts/`: Geist, Geist Mono and Instrument Serif, self-hosted (SIL Open Font License)
- `assets/files/nikhilesh-reddy-resume.pdf`: the résumé the site links to

The search is extractive: it only shows stored passages and says so when nothing matches.
Every project number comes from that repository's README; all benchmark data there is synthetic and seeded.
