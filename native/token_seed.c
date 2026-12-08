/* Thin SQW metadata/tokenizer adapter. No weights are opened or manipulated.
 * Build against the SAME SQW source snapshot and its native core archive.
 * The metadata visitor is private: pin/requalify this binding when SQW changes. */
#include "package_metadata.h"
#include "lora_tokenizer_identity.h"
#include "lora_chat_labels.h"
#include "ara_configuration.h"
#include "streamyqwen/tokenizer.h"
#include "streamyqwen/json.h"
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

#define INPUT_LIMIT 65536U
#define TOKEN_LIMIT 16384U
typedef struct request {
    int sampling,labeling,listing;
    uint64_t state;
    size_t count, bytes;
    unsigned char *input;
} request;

static uint64_t next_random(uint64_t *state) {
    uint64_t z=(*state+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}

static size_t uniform(request *r,size_t bound) {
    uint64_t b=(uint64_t)bound, threshold=(UINT64_C(0)-b)%b, value;
    do {value=next_random(&r->state);} while(value<threshold);
    return (size_t)(value%b);
}

static int print_name(const char *text) {
    sqw_json_value value={.kind=SQW_JSON_STRING,
        .as.text={(const unsigned char *)text,strlen(text)}};
    sqw_json_buffer buffer={0};
    if(sqw_json_encode(&value,(sqw_json_encode_limits){4096,2,4},&buffer))return 1;
    int failed=fwrite(buffer.data,1,buffer.size,stdout)!=buffer.size;
    sqw_json_buffer_free(&buffer);
    return failed;
}

static void print_ids(const size_t *ids,size_t count) {
    putchar('[');
    for(size_t i=0;i<count;i++)printf("%s%zu",i?",":"",ids[i]);
    putchar(']');
}

static int eos(const sqw_package *p,size_t id) {
    for(size_t i=0;i<p->manifest.eos_token_id_count;i++)if(p->manifest.eos_token_ids[i]==id)return 1;
    return 0;
}

static int audit_labels(const sqw_package *p,request *r,const char *identity) {
    sqw_lora_data_record *record=NULL;
    sqw_lora_labelled_example *example=NULL;
    sqw_lora_data_record_limits rl={{INPUT_LIMIT,33554432U,32,65536},128,33554432U};
    sqw_lora_chat_label_limits ll={128,4*INPUT_LIMIT,4096,33554432U};
    int rc=sqw_lora_data_record_open(r->input,r->bytes,&rl,&record,NULL,NULL);
    if(!rc)rc=sqw_lora_chat_labels_open(p,record,&ll,&example,NULL,NULL);
    const sqw_lora_labelled_view *v=rc?NULL:sqw_lora_labelled_example_view(example);
    if(!v||!v->count||!v->supervised)rc=1;
    if(!rc) {
        size_t first=SIZE_MAX,last=SIZE_MAX,eos_count=0;
        fputs("{\"helper\":\"sqwdreamer-tokenizer-v1\",\"operation\":\"labels\",\"weights_read\":false,\"tokenizer_identity\":",stdout);
        rc=print_name(identity);
        printf(",\"input_tokens\":%zu,\"supervised_tokens\":%zu,\"input_ids\":",v->count,v->supervised);
        print_ids(v->tokens,v->count);
        fputs(",\"causal_labels\":[",stdout);
        for(size_t i=0;i<v->count;i++) {
            if(i)putchar(',');
            if(v->labels[i]==SIZE_MAX)fputs("null",stdout);
            else {
                printf("%zu",v->labels[i]);
                if(first==SIZE_MAX)first=i;
                last=i;eos_count+=(size_t)eos(p,v->labels[i]);
            }
        }
        printf("],\"first_supervised_position\":%zu,\"last_supervised_position\":%zu,\"eos_targets\":%zu,\"last_target_is_eos\":%s}",first,last,eos_count,eos(p,v->labels[last])?"true":"false");
        putchar('\n');
    }
    sqw_lora_labelled_example_free(example);sqw_lora_data_record_free(record);
    return rc||ferror(stdout);
}

static int list_modules(const sqw_package *package,const char *identity) {
    if(package->resident_tensor_entries>100000U)return 1;
    fputs("{\"helper\":\"sqwdreamer-tokenizer-v1\",\"operation\":\"ara_modules\",\"weights_read\":false,\"tokenizer_identity\":",stdout);
    if(print_name(identity))return 1;
    fputs(",\"modules\":[",stdout);
    size_t count=0;
    for(size_t i=0;i<package->resident_tensor_entries;i++) {
        const sqw_tensor_entry *entry=sqw_package_tensor_entry(package->resident_tensors,package->resident_tensor_entries,i);
        if(!entry)return 1;
        if(entry->shape_rank!=2||!sqw_ara_configuration_target_supported(entry->canonical_name))continue;
        if(!entry->shape_dims[0]||!entry->shape_dims[1])return 1;
        if(count++)putchar(',');
        fputs("{\"tensor\":",stdout);
        if(print_name(entry->canonical_name))return 1;
        printf(",\"inputs\":%zu,\"outputs\":%zu}",entry->shape_dims[1],entry->shape_dims[0]);
    }
    printf("],\"count\":%zu}\n",count);
    return ferror(stdout)?1:0;
}

static int visit(const sqw_package *package,void *data) {
    request *r=data;
    size_t n=package->manifest.vocab_size;
    if(!n||n>10000000U||!package->vocab)return 1;
    char identity[SQW_LORA_TOKENIZER_ID_SIZE];
    sqw_lora_tokenizer_identity_limits limits={10000000U,134217728U};
    if(sqw_lora_tokenizer_identity(package,&limits,identity,sizeof identity,NULL,NULL))return 1;
    if(r->listing)return list_modules(package,identity);
    if(r->labeling)return audit_labels(package,r,identity);
    unsigned char *allowed=malloc(n);
    size_t *pool=malloc(n*sizeof(*pool));
    if(!allowed||!pool){free(allowed);free(pool);return 1;}
    memset(allowed,1,n);
    /* Conservatively exclude all declared added tokens, including ordinary added
     * entries, as well as native special/EOS tokens. This pool policy is explicit. */
    for(size_t kind=0;kind<2;kind++) {
        const sqw_special_token_entry *items=kind?package->added_tokens:package->special_tokens;
        size_t count=kind?package->added_token_count:package->special_token_count;
        for(size_t i=0;i<count;i++)if(items[i].token) {
            int id=sqw_package_token_id(package,items[i].token);
            if(id>=0&&(size_t)id<n)allowed[id]=0;
        }
    }
    for(size_t i=0;i<package->manifest.eos_token_id_count;i++) {
        size_t id=package->manifest.eos_token_ids[i];
        if(id<n)allowed[id]=0;
    }
    size_t eligible=0;
    for(size_t i=0;i<n;i++) {
        const char *token=package->vocab[i];
        if(!token||!token[0]||strstr(token,"<|")||strstr(token,"[unused"))allowed[i]=0;
        if(allowed[i])pool[eligible++]=i;
    }
    if(!eligible){free(allowed);free(pool);return 1;}
    size_t sampled[64];
    sqw_token_list encoded={0};
    char *text=NULL;
    size_t bytes=0;
    int rc=0;
    if(r->sampling) {
        for(size_t i=0;i<r->count;i++)sampled[i]=pool[uniform(r,eligible)];
        rc=sqw_detokenize_token_ids_bytes(package,sampled,r->count,0,&text,&bytes);
        if(bytes>INPUT_LIMIT)rc=1;
    }else {
        rc=sqw_tokenize_prompt_bytes_limited(package,(const char *)r->input,r->bytes,
                (sqw_tokenizer_limits){INPUT_LIMIT,TOKEN_LIMIT},&encoded);
    }
    if(!rc) {
        fputs("{\"helper\":\"sqwdreamer-tokenizer-v1\",\"weights_read\":false,\"model_name\":",stdout);
        rc=print_name(package->manifest.model_name);
        fputs(",\"tokenizer_identity\":",stdout);
        if(print_name(identity))rc=1;
        printf(",\"vocab_size\":%zu,\"eligible_vocab_size\":%zu,\"pool_policy\":\"exclude-special-added-eos-delimiters-v1\",",n,eligible);
        if(r->sampling) {
            fputs("\"sampled_ids\":",stdout);print_ids(sampled,r->count);
            fputs(",\"decoded_hex\":\"",stdout);
            static const char digits[]="0123456789abcdef";
            for(size_t i=0;i<bytes;i++) {
                unsigned char c=(unsigned char)text[i];
                putchar(digits[c>>4]);putchar(digits[c&15]);
            }
            fputs("\"",stdout);
        }else {
            int safe=1;
            for(size_t i=0;i<encoded.count;i++)if(encoded.ids[i]>=n||!allowed[encoded.ids[i]])safe=0;
            fputs("\"encoded_ids\":",stdout);print_ids(encoded.ids,encoded.count);
            printf(",\"ordinary_only\":%s",safe?"true":"false");
        }
        fputs("}\n",stdout);
    }
    free(text);sqw_token_list_free(&encoded);free(allowed);free(pool);
    return rc||ferror(stdout);
}

static int number(const char *text,uint64_t *out) {
    if(!text||!*text)return 1;
    for(const char *p=text;*p;p++)if(*p<'0'||*p>'9')return 1;
    char *end=NULL;errno=0;
    uintmax_t value=strtoumax(text,&end,10);
    if(errno||!end||*end||value>UINT64_MAX)return 1;
    *out=(uint64_t)value;return 0;
}

int main(int argc,char **argv) {
    request r={0};
    if(argc==5&&!strcmp(argv[2],"sample")) {
        uint64_t count=0;
        if(number(argv[3],&r.state)||number(argv[4],&count)||count<4||count>64)return 2;
        r.sampling=1;r.count=(size_t)count;
    }else if(argc==3&&!strcmp(argv[2],"modules")) {
        r.listing=1;
    }else if(argc==3&&(!strcmp(argv[2],"encode")||!strcmp(argv[2],"labels"))) {
        r.labeling=!strcmp(argv[2],"labels");
        r.input=malloc(INPUT_LIMIT+1);
        if(!r.input)return 1;
        r.bytes=fread(r.input,1,INPUT_LIMIT+1,stdin);
        if(ferror(stdin)||r.bytes>INPUT_LIMIT){free(r.input);return 2;}
    }else {
        fputs("usage: sqwdreamer-tokenizer PACKAGE sample SEED COUNT | PACKAGE modules | PACKAGE encode|labels < INPUT\n",stderr);
        return 2;
    }
    int result=sqw_private_package_visit_metadata(argv[1],visit,&r);
    free(r.input);
    if(result)fputs("native metadata/tokenizer operation failed\n",stderr);
    return result?1:0;
}
