"""Run the baseline, existing Transformer evaluation, and comparison locally."""
import argparse
import subprocess
import sys

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--skip-baseline",action="store_true")
    parser.add_argument("--local-files-only",action="store_true")
    parser.add_argument("--max-fpr",type=float,default=0.25)
    args=parser.parse_args()
    if not 0<=args.max_fpr<=1 or args.batch_size<1:
        parser.error("Invalid arguments")
    def run(module,*flags):
        print("\nRunning",module,flush=True)
        subprocess.run([sys.executable,"-m",module,*flags],check=True)
    if not args.skip_baseline:
        run("person1.train_baseline","--max-fpr",str(args.max_fpr))
    flags=["--batch-size",str(args.batch_size),"--max-fpr",str(args.max_fpr)]
    if args.local_files_only: flags.append("--local-files-only")
    run("person1.evaluate_transformer",*flags)
    run("person1.compare_models")

if __name__=="__main__":
    main()
