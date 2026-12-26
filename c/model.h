/* A model folder as Hugging Face publishes it: config.json, *.safetensors, tokenizer.json. */
#ifndef MODEL_H
#define MODEL_H
#include <stddef.h>

/* ---- JSON */
typedef struct Json {
    char kind;                          /* '{' '[' '"' '0' for a number, 't' 'f' 'n' for true, false, null */
    char *key;                          /* its name inside an object */
    char *text;                         /* of a string */
    size_t bytes;                       /* of the string */
    double number;
    struct Json *first, *next;
} Json;
char *file_read(const char *path, size_t *bytes);       /* the whole file and a final zero; NULL if there is none */
Json *json_parse(char *text);           /* works inside `text`, which must stay */
Json *json_file(const char *path);
Json *json_get(const Json *object, const char *key);    /* NULL if absent */
double json_number(const Json *object, const char *key, double otherwise);

/* ---- weights */
typedef struct { char *name, kind[8]; const unsigned char *data; long shape[4], count; int dims; } Tensor;
typedef struct {
    char *folder, *type;
    long blocks, width, units, heads, groups, d, tokens;
    long experts, active;               /* small MLPs per block and how many each token visits; 0 for one common MLP */
    float eps;
    float focus, branch, lift, cool;    /* multipliers: attention scores, outputs of both halves of a block, first states; cool divides the scores of the next token */
    double theta;
    int tied;                           /* the tokens' own vectors also score the next token */
    const char *system, *user, *answer, *end;           /* a conversation: system S user Q answer A end */
    Tensor *tensor;
    long tensors;
} Model;
Model *model_open(const char *folder);
Model *model_tensors(const char *pattern);              /* only the tensors of the files that match, e.g. of an adapter */
const Tensor *model_find(const Model *m, const char *name);             /* NULL if absent */
const Tensor *model_tensor(const Model *m, const char *name, ...);      /* stops the program if absent */
void tensor_read(const Tensor *t, long first, long count, float *out);  /* 16 or 32 bits in the file, 32 here */
char *request_for(const char *text, char *const *earlier, long n);     /* the request for a text that has none of its own; it must differ from n earlier ones */
void tensor_soon(const Tensor *t);      /* it will be needed soon: the system may read it from the disk now */
/* a text with conversations in the form of ChatML (<|im_start|>user ...), in the model's own form; new */
char *model_chat(const Model *m, const char *text);

/* ---- tokens */
typedef struct Tokenizer Tokenizer;
Tokenizer *tokenizer_open(const char *folder);
long tokenizer_ids(const Tokenizer *t, const char *text, size_t bytes, int **ids);     /* appends nothing; *ids is new */
int tokenizer_id(const Tokenizer *t, const char *word);                 /* of a special token such as <|im_end|>, or -1 */
char *tokenizer_text(const Tokenizer *t, const int *ids, long n);       /* new */
#endif
