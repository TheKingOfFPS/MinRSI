def batches(ids,mode,width):
    if mode=="greedy":
        for start in range(0,len(ids),width):
            yield ids[start:start+width],0,1
        return
    if width>=32:
        nq=width//32
        for j in range(0,len(ids),nq):
            yield ids[j:j+nq],0,32
    else:
        for q in ids:
            for d in range(0,32,width):
                yield [q],d,min(width,32-d)
