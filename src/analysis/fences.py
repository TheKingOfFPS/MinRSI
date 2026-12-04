import re
f='\x60'*3
op=re.compile('^ {0,3}'+f+'python[ \\t]*$',re.M|re.I)
code=re.compile('^ {0,3}'+f+'python[ \\t]*\\n.*?^ {0,3}'+f+'[ \\t]*\\r?$',re.M|re.S|re.I)
header=re.compile('^ {0,3}'+f+'output[ \\t]*$',re.M|re.I)
ordered=re.compile('^ {0,3}'+f+'python[ \\t]*\\r?\\n(?:(?!^ {0,3}'+f+').)*^ {0,3}'+f+'[ \\t]*\\r?\\n\\s*^ {0,3}'+f+'output[ \\t]*\\r?\\n(?P<body>(?:(?!^ {0,3}'+f+').)*)^ {0,3}'+f+'[ \\t]*\\r?$',re.M|re.S|re.I)

def classify(text):
    return bool(op.search(text)), bool(code.search(text) and header.search(text)), any(m["body"].strip() for m in ordered.finditer(text))
