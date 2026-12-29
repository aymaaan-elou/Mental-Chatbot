"""Optional full reproducibility run (not required to use bundled trained model)."""
import subprocess
import sys

def main():
    for module in ("person2.train_verifier","person2.template_stress_test","person2.evaluate_verifier"):
        subprocess.run([sys.executable,"-m",module],check=True)
    subprocess.run([sys.executable,"-m","unittest","person2.test_person2","-v"],check=True)

if __name__=="__main__":
    main()
