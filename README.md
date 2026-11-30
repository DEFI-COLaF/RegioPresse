# RegioPresse

RegioPress is an historical and regional press corpus with language identification. 

## Production
1. Document Layout Analysis models: We used the LADaS framework, dataset and models (Layout Annotation Dataset with SegmOnto) and finetuned it with 200 pages randomly selected in the Presse Régionale portal of Gallica and manually annotated. We created another modele (Article-recognizer) for article segmentation.
2. ATR Pipeline: the process_image script enable the DLA models segmentation ladas and article) and merge it with the textlines contained in the BNF ALTO files.<br/>
   To use it: ```python pipeline/process_image.py   --data 1_data_exemple   --ladas-model ./2_DLA/ladas-ft-article.safetensors   --article-model ./2_DLA/article-detector.safetensors   --continue-on-error```

4. LADaS2TEI was used to transform ALTO XML outputs of Kraken into TEI files.
5. LID

## Corpus description
### Table: Distribution of the RegioPresse corpus and languages detected by the LID pipeline

Results are presented according to the language metadata in Gallica. French results are also included, as most publications are bilingual.

| Language | N° | Issues | Articles | Lang. Swa. | Lang. Zab. |
|:---|---:|---:|---:|:---|:---|
| Burgundian | 1 | 3,459 | 68,292 | fr (61,791), bour (1,146), pica (985) | fr (26,104), frp (21,561), pica (8,223) |
| Breton | 9 | 1,215 | 26,147 | fr (10,973), poit (4,150), bret (1,940) | frp (7,637), fr (3,694), bret (2,516) |
| Picard | 11 | 1,477 | 18,218 | pica (10,931), fr (4,745), poit (1,099) | pica (10,120), nrm (3,254), frp (2,093) |
| Poit.-Saint. | 5 | 14 | 835 | fr (354), bour (281), poit (140) | frp (299), pica (179), fr (141) |
| Corsican | 4 | 304 | 5,314 | cors (1,668), fr (1,234), poit (641) | cors (2,201), scn (720), fr (464) |
| **Occitan** | **50** | **5,044** | **46,358** | **prov (18,958), fr (13,732), lang (6,352)** | **frp (24,461), oci (8,778), fr (5,336)** |
| *Including the following individual language categories:* | | | | | |
| Gascon | 4 | 47 | 594 | gasc (361), poit (63), bour (60) | frp (360), oci (111), pica (50) |
| Languedocian | 15 | 1,754 | 14,824 | fr (5,862), lang (3,947), prov (3,137) | frp (5,988), oci (3,986), fr (2,258) |
| Occitan | 4 | 149 | 1,546 | lang (690), prov (391), gasc (113) | oci (1,043), frp (224), cat (135) |
| Provençal | 27 | 3,094 | 29,394 | prov (15,403), fr (7,734), lang (1,710) | frp (17,889), oci (3,638), fr (3,017) |
| **Total** | **83** | **11,769** | **170,355** | | |

**Notes:**
- N°: press publications.
- Issues: digitised issues.
- Articles: number of TEI article divisions.
- Lang. Swa.: most frequent languages detected using the Swadesh list method.
- Lang. Zab.: most frequent languages detected using the zabanshenas model.

**Language codes:** fr: French; bour: Burgundian; bret: Breton; cors: Corsican; gasc: Gascon; lang: Languedocian; pica: Picard; poit: Poitevin-Saintongeais; prov: Provençal; frp: Arpitan; cat: Catalan; nrm: Normand; scn: Sicilian; oci: Occitan.
## Credits
This work has been done within the Défi [COLaF](https://colaf.huma-num.fr/), Corpus et Outils pour les Langues de France, de l'Inria.
## Licence
XML/TEI files are CC-BY.</br> 
![68747470733a2f2f692e6372656174697665636f6d6d6f6e732e6f72672f6c2f62792f322e302f38387833312e706e67](https://user-images.githubusercontent.com/56683417/115525743-a78d2400-a28f-11eb-8e45-4b6e3265a527.png)

## Cite this repository
%TODO

## Contacts
If you have any questions or remarks, please contact colaf@inria.fr.
