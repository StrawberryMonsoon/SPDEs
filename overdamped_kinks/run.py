"""Run 'python run.py' for a local demo. Long simulations require an explicit study."""
import argparse
import os
from pathlib import Path
import sys

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'

from settings import BETAS, BUDGET_GB, jobs
from storage import Budget, locked, estimate
from experiment import run_pair, read_history
from report import report, compare, table, detector_plot
from validation import sensitivity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('study', nargs='?', default='demo',
                   choices=['demo','plan','validate','main','size','refine','all'])
    p.add_argument('--beta',type=float,choices=BETAS,help='Run just the selected inverse temperature')
    p.add_argument('--root',type=Path,default=Path('results'))
    p.add_argument('--budget-gb',type=float,default=BUDGET_GB)
    p.add_argument('--blocks',type=int,help='Pause after this many total blocks per start, including warm-up')
    p.add_argument('--report-only',action='store_true',help='Regenerate plots from saved paired blocks')
    args = p.parse_args()
    if args.blocks is not None and args.blocks<=0:
        p.error('--blocks must be positive')
    if args.study in ('demo','validate') and args.beta is not None:
        p.error('The short controls use beta 6.')
    if args.budget_gb<=0 or not args.budget_gb<float('inf'):
        p.error('Choose a finite positive output budget.')
    if args.study=='validate' and (args.report_only or args.blocks):
        p.error('validate runs a fixed short path without checkpointing')
    if args.study=='plan' and args.report_only:
        p.error('Use --report-only with the desired study')
    candidates = [] if args.study=='validate' else jobs('all' if args.study=='plan' else args.study)
    selected = [c for c in candidates if args.beta is None or c.beta==args.beta]
    if candidates and not selected:
        p.error('No matching temperature in this study.')
    if args.study=='plan':
        print('Two starts per row, maximum measurement duration. Decimal MB.')
        for c in selected:
            pop,total = estimate(c)
            print(f'{c.name}: {c.n:,} sites | populations {pop/1e6:.1f} | estimated total {total/1e6:.1f}')
        total = sum(estimate(c)[1] for c in selected)
        print(f'Estimated total {total/1e9:.3f} GB. Shared output budget {args.budget_gb:g} GB.')
        if total > args.budget_gb*1e9:
            print('Plan exceeds budget. A run will pause before crossing its output cap.')
        return
    with locked(args.root):
        budget = Budget(args.root,args.budget_gb)
        if args.study=='validate':
            rows = sensitivity(budget)
            table(rows,budget.root/'sensitivity.csv',budget)
            detector_plot(rows,budget)
            for r in rows:
                print(r)
            print('Short detector comparison only. No equilibrium or physical rate claim.')
            return
        for c in selected:
            if args.report_only:
                import json
                folder = budget.root/c.name
                state = json.loads((folder/'summary.json').read_text())
                history = read_history(folder,state['done'],c)
            else:
                folder,state,history = run_pair(c,budget,stop_after=args.blocks)
            if state['done']:
                report(c,folder,state,history,budget)
            print(folder, state['status'])
            if not c.demo and state['analysis'] and state['analysis']['issues']:
                print('Unmet checks:', ', '.join(state['analysis']['issues']))
        compare(candidates,budget,args.study)
        print(f'Output in {budget.root} ({budget.used/1e6:.2f} MB).')
        if args.study=='demo':
            print('Demo only. Run python run.py validate for the detector comparison.')


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('Interrupted. Rerun the command to resume the last committed pair of blocks.')
    except OSError as e:
        sys.exit(str(e))
