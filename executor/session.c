/* x86-64 Linux driver. One interpreter, one namespace, four model cells.
 * PID 1 witnesses only kernel stops at the immutable outer dispatch site;
 * the guest's stdout/stderr are always data. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ptrace.h>
#include <unistd.h>

typedef struct _object Obj;
extern void gate(unsigned status);
__asm__(
 ".text\n.global gate\ngate:\n"
 "cmp $2,%edi\nje 1f\ntest %edi,%edi\njne 2f\n"
 "int3\n.global gate_ok\ngate_ok:\nret\n"
 "1: int3\n.global gate_ready\ngate_ready:\nret\n"
 "2: int3\n.global gate_error\ngate_error:\nret\n");

static int read_all(void *out, size_t size) {
    char *dst=out;
    while (size) {
        ssize_t n=read(STDIN_FILENO,dst,size);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return 0;
        size-=n;
        dst+=n;
    }
    return 1;
}
#define F(type,name,args) type (*name)args = dlsym(lib,#name); if (!name) return 72
int main(void) {
    void *lib=dlopen("libpython3.12.so.1.0",RTLD_NOW|RTLD_GLOBAL);
    if (!lib || ptrace(PTRACE_TRACEME,0,0,0)<0) return 70;
    F(void,Py_Initialize,(void));
    F(int,PyRun_SimpleStringFlags,(const char*,void*));
    F(Obj*,PyImport_AddModule,(const char*));
    F(Obj*,PyObject_GetAttrString,(Obj*,const char*));
    F(Obj*,PyObject_CallOneArg,(Obj*,Obj*));
    F(Obj*,PyUnicode_DecodeUTF8,(const char*,ssize_t,const char*));
    F(Obj*,PyErr_GetRaisedException,(void));
    F(void,Py_DecRef,(Obj*));
    Py_Initialize();
    if (PyRun_SimpleStringFlags("import sys; sys.path.insert(0,'/opt/tir'); import guest; guest.activate()",NULL)) return 70;
    Obj *module=PyImport_AddModule("guest");
    Obj *evaluate=PyObject_GetAttrString(module,"evaluate");
    Obj *report=PyObject_GetAttrString(module,"report_error");
    if (!evaluate || !report) return 70;
    unsigned status=2;
    for (;;) {
        if (fflush(NULL)!=0) return 71;
        gate(status);
        unsigned char h[4];
        if (!read_all(h,4)) return 0;
        unsigned n=((unsigned)h[0]<<24)|((unsigned)h[1]<<16)|((unsigned)h[2]<<8)|h[3];
        char src[15001];
        if (n>15000 || !read_all(src,n)) return 71;
        Obj *text=PyUnicode_DecodeUTF8(src,n,"strict");
        if (!text) return 71;
        Obj *out=PyObject_CallOneArg(evaluate,text);
        Py_DecRef(text);
        status=out==NULL;
        if (status) {
            Obj *exception=PyErr_GetRaisedException();
            if (!exception) return 71;
            out=PyObject_CallOneArg(report,exception);
            Py_DecRef(exception);
            if (!out) return 71;
        }
        Py_DecRef(out);
    }
}
