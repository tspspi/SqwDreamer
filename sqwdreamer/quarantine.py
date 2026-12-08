"""Conservative text/declared-lineage exclusions; never returns protected text."""
import re
from .util import digest

ORIGIN_KEYS={'id','family','template_id','ancestors'}


def origin(value):
    result={key:value[key] for key in ORIGIN_KEYS if key in value}
    for key,item in result.items():
        if key=='id' and type(item) is int:
            result[key]=str(item);continue
        if key=='ancestors':
            if not isinstance(item,list) or any(not isinstance(x,str) or not x or len(x)>1024 for x in item):
                raise ValueError('ancestors must be nonempty identifier strings')
        elif not isinstance(item,str) or not item or len(item)>1024:
            raise ValueError('question origin identifiers must be nonempty bounded strings')
    return result


def normalized(text):return ' '.join(text.split()).casefold()


def features(text):
    masked=re.sub(r'\b\d+(?:[.,]\d+)*(?:/\d+)?\b',' NUMBER ',text.casefold())
    tokens=re.findall(r'\w+',masked)
    return tuple(tokens),set(tuple(tokens[i:i+3]) for i in range(len(tokens)-2))


def tags(value):
    result={('id',item) for item in value.get('ancestors',[])}
    if value.get('id'):result.add(('id',value['id']))
    for key in ('family','template_id'):
        if value.get(key):result.add((key,value[key]))
    return result


class Boundary:
    def __init__(self,policy='exact',threshold=0.8,min_tokens=12):
        self.policy,self.threshold,self.min_tokens=policy,threshold,min_tokens
        self.records=[]

    def add(self,record):
        text=record['question']
        tokens,grams=features(text)
        self.records.append((normalized(text),tokens,grams,tags(origin(record)),digest(text)))

    def check(self,text,provenance=None):
        exact=normalized(text);tokens,grams=features(text);lineage=tags(origin(provenance or {}))
        for protected,template,other,ancestry,pin in self.records:
            reason=None;score=None
            if exact==protected:reason='exact_question'
            elif self.policy=='template_similarity':
                if lineage & ancestry:reason='declared_family_template_or_ancestry'
                elif len(tokens)>=self.min_tokens and len(template)>=self.min_tokens:
                    if tokens==template:reason='numeric_template'
                    elif grams and other:
                        score=len(grams & other)/len(grams | other)
                        if score>=self.threshold:reason='template_shingle_overlap'
            if reason:
                return {'allow':False,'policy':self.policy,'reason':reason,'protected_question_hash':pin,'similarity':score}
        return {'allow':True,'policy':self.policy,'reason':'no_detected_overlap',
                'limit':'lexical and declared-lineage checks do not prove semantic independence'}
