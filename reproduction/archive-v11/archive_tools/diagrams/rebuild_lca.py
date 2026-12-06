"""Reassemble Figure 3 using the original losslessly extracted raster at its printed size."""
from pathlib import Path
import argparse
import fitz

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,help="Destination PDF")
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    image=Path(__file__).with_name("lca_original.png")
    with fitz.open() as doc:
        page=doc.new_page(width=669,height=452.25)
        page.insert_image(page.rect,filename=str(image))
        doc.save(args.output,deflate=True)
if __name__=="__main__":
    main()
