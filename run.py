"""Reproduce every number in the paper's Sect. 5:  python run.py

  python run.py                    download + analyse all runs in data/runs.txt
  python run.py --runs FILE        use another run list (e.g. a subset)
  python run.py --skip-download    analyse what is already in cache/
"""
import argparse
import json

from agentcost import analyze, escalate, extract, figures, paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default=paths.RUN_LIST, help='run list (one HAL zip name per line)')
    ap.add_argument('--skip-download', action='store_true', help='skip step 1')
    ap.add_argument('-v', '--verbose', action='store_true', help='print result tables')
    args = ap.parse_args()

    if not args.skip_download:
        print('1/4 extract')
        extract.main(paths.read_run_list(args.runs))
    paths.ensure()
    print('2/4 analyze')
    summ = analyze.main(verbose=args.verbose)
    print(json.dumps({k: v for k, v in summ.items() if not isinstance(v, list)}, indent=1))
    print('3/4 escalate')
    esc = escalate.main()
    print(f'    eta improved in {int(esc.eta_up.sum())} of {len(esc)} escalation pairs')
    print('4/4 figures')
    print(f'    {figures.main()} series -> {paths.RESULTS}')


if __name__ == '__main__':
    main()
