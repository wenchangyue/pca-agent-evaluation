# Bundled dataset evidence

Use assessments UA-0001 to UA-0009 and the public metadata they were made from: sample identifiers and types, sample
lists, attribute dictionaries and file records from cBioPortal, the NCI Genomic Data Commons (open-access tier) and NCBI
GEO. `completeness.json` holds, per cBioPortal attribute, the number of patients with and without a value and, for status fields,
the number of events, with retrieval times. It contains no category labels or clinical values. The sample lists contain the
public sample and patient identifiers of these studies. Clinical values, sequence data and expression matrices are not
included; an analysis downloads them from the original source when it runs.

Every file under `UA-*` is checked against its recorded SHA-256 on each use. Web pages, PDF forms and GEO text records that
supported an assessment are third-party documents; they are not copied here. Their hashes were checked when this folder was
built and are listed under `hash_only` in `pins.json`; they cannot be checked again on your computer, and `pca_find_data` names
them in `evidence_not_rechecked_here`.

Attribution: cBioPortal for Cancer Genomics; The Cancer Genome Atlas Research Network; GEO series GSE70768, GSE70769 and
GSE116918 and their submitters. Cite the original study when you publish an analysis. The software licence does not
extend to these data.
