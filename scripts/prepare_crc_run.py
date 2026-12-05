"""Create a fresh external run folder; data preparation only, no training."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment',choices=['mgcn','implant','lightgcn'])
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--mgcn-checkout',type=Path,help='Clean local author checkout at the recorded commit')
    p.add_argument('--copy-only',action='store_true',help='Stage code without preprocessing or importing torch')
    a=p.parse_args(); target=a.run_dir.resolve(); data=a.data_dir.resolve()
    if target.exists():p.error('run-dir must not exist; published or previous results are never overwritten')
    if target.is_relative_to(ROOT):p.error('Use a run directory outside the repository')
    if not data.is_dir():p.error('data-dir does not exist')
    source=ROOT/'experiments/crc2027'/a.experiment
    if a.experiment=='mgcn':
        if not a.mgcn_checkout:p.error('mgcn requires --mgcn-checkout')
        upstream=a.mgcn_checkout.resolve(); spec=json.loads((source/'upstream.json').read_text())
        commit=subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()
        if commit!=spec['commit']:p.error('MGCN checkout is not the recorded commit')
        if subprocess.check_output(['git','-C',str(upstream),'status','--porcelain'],text=True).strip():p.error('MGCN checkout must be clean')
        for rel,sha in spec['source_sha256'].items():
            if hashlib.sha256((upstream/rel).read_bytes()).hexdigest()!=sha:p.error('Upstream source hash differs: '+rel)
    shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    if a.experiment=='mgcn':
        # A local clone preserves the upstream checkout and its commit history.
        subprocess.run(['git','clone','-c','core.autocrlf=false','--no-hardlinks',str(upstream),str(target/'upstream')],check=True)
        subprocess.run(['git','-C',str(target/'upstream'),'checkout','--detach',spec['commit']],check=True)
    (target/'run_origin.json').write_text(json.dumps({'experiment':a.experiment,'data_dir':str(data),'preparation_complete':False},indent=2))
    if not a.copy_only:
        subprocess.run([sys.executable,str(target/'prepare.py')],cwd=target,env=dict(os.environ,CRC_DATA_DIR=str(data)),check=True)
        (target/'run_origin.json').write_text(json.dumps({'experiment':a.experiment,'data_dir':str(data),'preparation_complete':True},indent=2))
    print('Prepared code at',target,'; training has not been started.')

if __name__=='__main__':main()
