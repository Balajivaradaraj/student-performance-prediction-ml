# Dataset
This project uses the **Mathematics** course CSV from the UCI Student Performance dataset, not the Portuguese-language course.
There are 395 records from two Portuguese secondary schools. Each record's target is G3 (final grade, 0–20).
The original CSV and data dictionary are redistributed without modification under CC BY 4.0.
Credit: Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T.
Dataset page: https://archive.ics.uci.edu/dataset/320/student-performance
License: https://creativecommons.org/licenses/by/4.0/
Original archive: https://archive.ics.uci.edu/static/public/320/student+performance.zip

The training pipeline selects only a subset of columns. It excludes demographic characteristics, health, family background, alcohol consumption and cumulative absences. G1 and G2 are only used in the grade-informed mode. The data are historical, small and geographically specific, so outputs are not validated for other schools or curricula.
