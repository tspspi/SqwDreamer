"""Text-roundtrip seeding through the actual native tokenizer, locally or over SSH."""
import shlex
import subprocess
from .util import strict_json,digest


def command(base,args):
    if base[0]=='ssh':
        if len(base)<4:raise ValueError('SSH tokenizer command requires host, binary and package')
        return ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',base[1],shlex.join(base[2:]+args)]
    return base+args


def invoke(base,args,data=None):
    try:process=subprocess.run(command(base,args),input=data,capture_output=True,timeout=60)
    except subprocess.SubprocessError as error:raise ValueError('native tokenizer operation did not complete') from error
    if process.returncode:raise ValueError('native tokenizer helper failed; no alternate tokenizer substituted')
    if len(process.stdout)>1024*1024:raise ValueError('tokenizer response exceeds limit')
    result=strict_json(process.stdout.decode())
    if result.get('helper')!='sqwdreamer-tokenizer-v1' or result.get('weights_read') is not False:
        raise ValueError('unrecognized tokenizer helper contract')
    return result


def sample(settings,random_seed,count):
    base=settings['tokenizer_command']
    raw=invoke(base,['sample',str(random_seed),str(count)])
    ids=raw.get('sampled_ids')
    if not isinstance(ids,list) or len(ids)!=count or not all(type(i) is int and 0<=i<raw['vocab_size'] for i in ids):
        raise ValueError('invalid native sampled token IDs')
    decoded=bytes.fromhex(raw['decoded_hex'])
    text=decoded.decode('utf-8',errors='replace')
    encoded=invoke(base,['encode'],text.encode('utf-8'))
    if not raw.get('tokenizer_identity') or encoded.get('tokenizer_identity')!=raw['tokenizer_identity']:
        raise ValueError('native tokenizer identity changed or was not reported during roundtrip')
    controls=any(ord(c)<32 and c not in '\t\n\r' for c in text)
    return {'strategy':'random_tokens_text','seed':random_seed,'sampled_ids':ids,'decoded_hex':raw['decoded_hex'],
            'text':text,'utf8_replaced':text.encode('utf-8')!=decoded,'reencoded_ids':encoded['encoded_ids'],
            'ids_preserved_in_isolated_text':ids==encoded['encoded_ids'],'exact_prompt_token_insertion':False,
            'eligible':bool(text) and not controls and encoded['ordinary_only'],
            'helper':raw['helper'],'native_model_name':raw['model_name'],'vocab_size':raw['vocab_size'],
            'tokenizer_identity':raw['tokenizer_identity'],
            'eligible_vocab_size':raw['eligible_vocab_size'],'pool_policy':raw['pool_policy'],'command_digest':digest(base)}
