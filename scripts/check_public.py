"""Reject accidentally staged private deployment information and generated data."""
import ipaddress
import re
import subprocess
import sys


def issues(name,text):
    result=[]
    if name.split('/')[0] in {'local','private','runs','data','datasets','reports','artifacts','exports','adapters','checkpoints'}:
        result.append('generated/private artifact')
    suffixes=('.token','.sqw','.sqwlr','.safetensors','.gguf','.ckpt','.log','.sqlite','.jsonl')
    if name.endswith(suffixes) and not (name.startswith('tests/fixtures/') and name.endswith('.jsonl')):
        result.append('generated/private artifact')
    for value in re.findall(r'(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])',text):
        try:
            address=ipaddress.ip_address(value)
        except ValueError:
            continue
        if address.is_private and not address.is_loopback and not address.is_unspecified and not str(address).startswith(('192.0.2.','198.51.100.','203.0.113.')):
            result.append('internal network address')
    if re.search(r'\bllm\d+\.ai\b|/(?:usr/)?home/[a-zA-Z][\w.-]*/',text):
        result.append('internal hostname or user path')
    if re.search(r'(?i)"(?:bearer_token|api_key|password)"\s*:\s*"[^"\s]+"',text):
        result.append('literal credential')
    return sorted(set(result))


def main():
    names=subprocess.check_output(['git','diff','--cached','--name-only','--diff-filter=ACM','-z']).decode().split('\0')
    failures=[]
    for name in filter(None,names):
        content=subprocess.check_output(['git','show',':'+name]).decode('utf-8',errors='replace')
        found=issues(name,content)
        if found:failures.append(name+': '+', '.join(found))
    if failures:
        print('\n'.join(failures),file=sys.stderr)
        return 1
    print('Staged privacy check passed (heuristic; review the staged file list as well).')
    return 0


if __name__=='__main__':sys.exit(main())
