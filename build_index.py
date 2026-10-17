#!/usr/bin/env python3
# Rebuild page-aware index. Requires: pip install pymupdf. Put the four PDFs in ./pdfs.
# This simplified rebuild extracts text layers; use Tesseract separately for scanned pages.
import fitz,json,re
from pathlib import Path
BOOKS = [('Maths-I.pdf', 'Mathematics Part I', [(1, 29, 'Chapter 1 — Linear Equations in Two Variables'), (30, 54, 'Chapter 2 — Quadratic Equations'), (55, 80, 'Chapter 3 — Arithmetic Progression'), (81, 112, 'Chapter 4 — Financial Planning'), (113, 128, 'Chapter 5 — Probability'), (129, 168, 'Chapter 6 — Statistics'), (169, 176, 'Answers')]), ('Maths-II.pdf', 'Mathematics Part II', [(1, 29, 'Chapter 1 — Similarity'), (30, 46, 'Chapter 2 — Pythagoras Theorem'), (47, 90, 'Chapter 3 — Circle'), (91, 99, 'Chapter 4 — Geometric Constructions'), (100, 123, 'Chapter 5 — Co-ordinate Geometry'), (124, 139, 'Chapter 6 — Trigonometry'), (140, 163, 'Chapter 7 — Mensuration'), (164, 168, 'Answers')]), ('Science and Technology -I.pdf', 'Science and Technology - I', [(1, 15, 'Chapter 1 — Gravitation'), (16, 29, 'Chapter 2 — Periodic Classification of Elements'), (30, 46, 'Chapter 3 — Chemical Reactions and Equations'), (47, 61, 'Chapter 4 — Effects of Electric Current'), (62, 72, 'Chapter 5 — Heat'), (73, 79, 'Chapter 6 — Refraction of Light'), (80, 92, 'Chapter 7 — Lenses'), (93, 109, 'Chapter 8 — Metallurgy'), (110, 134, 'Chapter 9 — Carbon Compounds'), (135, 145, 'Chapter 10 — Space Missions')]), ('Science and Technology -II.pdf', 'Science and Technology - II', [(1, 11, 'Chapter 1 — Heredity and Evolution'), (12, 21, 'Chapter 2 — Life Processes in Living Organisms Part 1'), (22, 35, 'Chapter 3 — Life Processes in Living Organisms Part 2'), (36, 46, 'Chapter 4 — Environmental Management'), (47, 60, 'Chapter 5 — Towards Green Energy'), (61, 76, 'Chapter 6 — Animal Classification'), (77, 87, 'Chapter 7 — Introduction to Microbiology'), (88, 100, 'Chapter 8 — Cell Biology and Biotechnology'), (101, 108, 'Chapter 9 — Social Health'), (109, 120, 'Chapter 10 — Disaster Management')])]
def clean(s):
 s=s.replace("\x00"," ").replace("\u200b",""); return re.sub(r"\n{3,}","\n\n",re.sub(r"[ \t]+\n","\n",s)).strip()
def chapter(ranges,p):
 for a,b,t in ranges:
  if a<=p<=b:return t
 return "Front matter / unclassified"
def main():
 root=Path(__file__).parent; out=root/"index"; out.mkdir(exist_ok=True); pages=[]; chunks=[]
 for fn,title,ranges in BOOKS:
  path=root/"pdfs"/fn
  if not path.exists(): print("Missing",path); continue
  doc=fitz.open(path)
  for i,p in enumerate(doc):
   pdf=i+1; printed=pdf-10 if pdf>=11 else None; text=clean(p.get_text("text",sort=True)); ch=chapter(ranges,printed) if printed else "Front matter"
   pages.append({"book":title,"source_file":fn,"pdf_page":pdf,"printed_page_estimate":printed,"chapter":ch,"ocr_used":False,"text":text})
   start=0; ci=0
   while start<len(text):
    part=text[start:start+1350].strip()
    if len(part)>=40: chunks.append({"chunk_id":f"{Path(fn).stem.replace(' ','_')}_pdf{pdf:03d}_c{ci:02d}","book":title,"source_file":fn,"chapter":ch,"pdf_page":pdf,"printed_page_estimate":printed,"page_reference_note":"Estimated PDF page minus 10; verify visually.","ocr_used":False,"text":part});ci+=1
    if start+1350>=len(text): break
    start+=1170
 for name,data in [("textbook_pages.jsonl",pages),("textbook_chunks.jsonl",chunks)]:
  with open(out/name,"w",encoding="utf-8") as f:
   for x in data:f.write(json.dumps(x,ensure_ascii=False)+"\n")
 print("Indexed",len(pages),"pages and",len(chunks),"chunks in",out)
if __name__=="__main__": main()
