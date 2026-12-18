"""Selection rubric validator: awe demand numbers rig_fit novelty search."""
import argparse,json,pathlib,yaml
FIELDS=('awe','demand','numbers','rig_fit','novelty','search')
def score(spec):
    sel=(spec or {}).get('selection') or {}; missing=[f for f in FIELDS if not sel.get(f)]
    return {'passed':not missing,'missing':missing,'route':sel.get('route')}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('spec');a=ap.parse_args()
    r=score(yaml.safe_load(pathlib.Path(a.spec).read_text()));print(json.dumps(r));return 0 if r['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
