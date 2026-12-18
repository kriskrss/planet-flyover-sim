"""Hybrid pipeline: base pack, restyle prompt, ingest verify. No scraping."""
import argparse,json,pathlib,yaml
def prompt(spec):
    h=spec.get('hybrid') or {};style=h.get('style_preset','planetary_cinema')
    return f"Restyle wordless simulation, {style}. Preserve geometry motion anchors. No text watermark extra bodies."
def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['base','restyle','build']);ap.add_argument('film');a=ap.parse_args()
    d=pathlib.Path(a.film);spec=yaml.safe_load((d/'spec.yaml').read_text()) or {}
    out=d/'out';out.mkdir(exist_ok=True)
    rec={'command':a.command,'hybrid':spec.get('hybrid') or {},'prompt':prompt(spec),'instagram_ai_label':bool((spec.get('hybrid') or {}).get('enabled'))}
    (out/'hybrid_pack.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec));return 0
if __name__=='__main__':raise SystemExit(main())
