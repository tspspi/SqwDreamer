import json
import base64
import copy
import re
import time
import urllib.request
import urllib.error
from .config import token
from .util import strict_json

MAX_RESPONSE = 16 * 1024 * 1024


class NativeFailure(RuntimeError):
    def __init__(self,message,evidence):
        super().__init__(message)
        self.evidence=evidence


def transport_evidence(raw,status=None):
    return {'http_status':status,'response_body_base64':base64.b64encode(raw[:MAX_RESPONSE]).decode('ascii'),
            'response_bytes_observed':len(raw),'response_truncated':len(raw)>MAX_RESPONSE}


def http_body(model,content,settings,request_seed):
    body={'model':model['model'],'messages':[{'role':'system','content':settings['instruction']},{'role':'user','content':content}],
          'stream':False,'max_tokens':settings['max_tokens'],'temperature':settings['temperature'],'top_p':settings['top_p'],'seed':request_seed}
    if settings.get('input_mode')=='raw':
        del body['messages'];body['prompt']=content
    elif not settings['instruction']:body['messages']=body['messages'][1:]
    if 'enable_thinking' in settings:body['enable_thinking']=settings['enable_thinking']
    return body


class HTTPBackend:
    def __init__(self, model, timeout=600):
        self.model, self.timeout = copy.deepcopy(model), timeout

    def http(self, path, body=None):
        headers = {"Content-Type": "application/json"}
        secret = token(self.model)
        if secret:
            headers["Authorization"] = "Bearer " + secret
        url = self.model["url"].rstrip('/') + path
        data = json.dumps(body, allow_nan=False).encode() if body is not None else None
        request = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read(MAX_RESPONSE + 1)
                if len(raw) > MAX_RESPONSE:
                    raise NativeFailure("native response exceeds bounded transport limit",transport_evidence(raw))
                try:return strict_json(raw.decode('utf-8'))
                except (ValueError,UnicodeError):
                    raise NativeFailure('native response is not valid UTF-8 JSON',transport_evidence(raw)) from None
        except urllib.error.HTTPError as error:
            # Do not expose credentials or unrestricted native error bodies in CLI output.
            try:evidence=transport_evidence(error.read(MAX_RESPONSE+1),error.code)
            except OSError:evidence={'http_status':error.code,'response_body_unavailable':True}
            finally:error.close()
            raise NativeFailure(f"native HTTP status {error.code}",evidence) from None

    def probe(self):
        result = self.http('/v1/models')
        data=result.get('data') if isinstance(result,dict) else None
        if not isinstance(data,list) or any(not isinstance(item,dict) for item in data):
            raise NativeFailure('native discovery has an invalid model list',{'raw':result})
        if not any(item.get('id') == self.model['model'] for item in data):
            raise NativeFailure("configured model is not advertised by resident worker",{'raw':result})
        return {"backend": "http", "discovery": result, "expected_fingerprint": self.model['fingerprint'],
                "identity_limit": "operator-pinned artifact fingerprint; discovery alone does not attest weight bytes"}

    def generate(self, role, content, settings, request_seed):
        body=http_body(self.model,content,settings,request_seed)
        raw_mode=settings.get('input_mode')=='raw'
        start = time.monotonic()
        raw = self.http('/v1/completions' if raw_mode else '/v1/chat/completions', body)
        def invalid(message):
            return NativeFailure(message,{'raw':raw,'seconds':time.monotonic()-start,'input_mode':'completion_api' if raw_mode else 'chat_api'})
        if not isinstance(raw,dict):raise invalid('native response must be an object')
        if raw.get('model') != self.model['model']:
            raise invalid("native response model identity mismatch")
        choices = raw.get('choices')
        if not isinstance(choices, list) or len(choices) != 1:
            raise invalid("expected exactly one native completion")
        choice = choices[0]
        if not isinstance(choice,dict):raise invalid('native completion must be an object')
        message = choice.get('message', {})
        if not isinstance(message,dict):raise invalid('native message must be an object')
        final = choice.get('text') if raw_mode else message.get('content')
        if not isinstance(final, str):
            raise invalid("missing final response channel")
        reasoning = message.get('reasoning_content', message.get('reasoning'))
        if reasoning is not None and not isinstance(reasoning, str):
            raise invalid("invalid reasoning channel")
        usage=raw.get('usage',{})
        if not isinstance(usage,dict):raise invalid('native usage must be an object')
        count = usage.get('completion_tokens')
        if count is not None and (type(count) is not int or count < 0):
            raise invalid("invalid native token accounting")
        return {"final": final, "reasoning": reasoning, "reasoning_status": "raw_unsplit" if raw_mode else ('disabled' if settings.get('enable_thinking') is False else ('exposed' if reasoning is not None else 'not_reported')),
                "finish_reason": choice.get('finish_reason'), "generated_tokens": count,
                "input_tokens": raw.get('usage', {}).get('prompt_tokens'), "raw": raw,
                "prompt_format_requested":raw.get('prompt_format_requested'),
                "prompt_format_resolved":raw.get('prompt_format_resolved'),
                "input_mode":"completion_api" if raw_mode else "chat_api",
                "seconds": time.monotonic()-start, "simulated": False}


class FakeBackend:
    """Deterministic engineering fixture; never evidence of model learning."""
    def __init__(self, model, timeout=600):
        self.model = copy.deepcopy(model)

    def probe(self):
        return {"backend": "fake", "simulated": True, "model": self.model['model']}

    def generate(self, role, content, settings, request_seed):
        if role == 'proposer':
            a, b = request_seed % 97 + 1, (request_seed // 97) % 97 + 1
            value = {"question": f"What is {a} + {b}? Give the exact integer.", "domain": "arithmetic", "answer_kind": "integer", "abstain": False}
        else:
            text = json.loads(content) if content.startswith('{') else {"question": content}
            q = text.get('question', content)
            numbers = re.search(r'(\d+) \+ (\d+)', q)
            answer = str(sum(map(int,numbers.groups()))) if numbers else "0"
            if role in ('solver', 'blind_solver', 'consolidator'):
                value = {"answer":answer,"derivation":f"Adding the two stated integers gives {answer}. Synthetic fixture derivation {request_seed}."}
            elif role == 'reformulator':
                value = {"question":"Find the result: "+q,"preserved":True,"mapping":"same stated quantities and operation, reformulated request"}
            elif role == 'reviewer':
                value = {"verdict":"pass","objection":"","severity":"none"}
            else:
                value = {"verdict":"pass","objection":"","severity":"none"}
        final = json.dumps(value)
        return {"final":final,"reasoning":"Synthetic fixture trace.","reasoning_status":"exposed",
                "finish_reason":"stop","generated_tokens":min(settings['max_tokens'],max(1,len(final)//4)),
                "input_tokens":len(content)//4,"raw":{"fixture":value},"seconds":0,"simulated":True}


def backend(cfg, role):
    model = cfg['models'][cfg['roles'][role]['model']]
    return (FakeBackend if cfg['backend'] == 'fake' else HTTPBackend)(model,cfg['limits']['timeout_seconds'])
