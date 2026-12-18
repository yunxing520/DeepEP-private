"""Host allocation contract and independent streaming progress model."""


def tail_layout(capacity,hidden,experts):
    if capacity != 512 or (hidden,experts) not in ((3840,384),(4096,640)):
        raise ValueError('Streaming dispatch requires capacity 512 and case3/case4')
    live = 4096+16*experts*4+17*capacity*8*(hidden+4)
    start = (live+127)//128*128
    allocated = (live+(2<<20)-1)//(2<<20)*(2<<20)
    if start+6*16*128 > allocated-8192:
        raise ValueError('Streaming counters overlap A5 calibration storage')
    return tuple(start+plane*16*128 for plane in range(6))


def packet_threshold(base,row):
    return base+row//128+1


def gather_rows(begin,rows,*,quantum=1):
    if quantum not in (1,8): raise ValueError('Gather quantum requires 1 or 8 rows')
    result=[[] for _ in range(28)]
    for worker in range(28):
        for start in range(begin+worker*quantum,begin+rows,28*quantum):
            result[worker].extend(range(start,min(start+quantum,begin+rows)))
    return result


def gather_runs(mapped,worker,*,slots,quantum=8):
    if slots<=0 or not 0<=worker<28 or quantum not in (1,8):
        raise ValueError('Invalid gather worker, slots or quantum')
    result=[]
    for start in range(worker*quantum,len(mapped),28*quantum):
        stop=min(start+quantum,len(mapped))
        row=start
        while row<stop:
            source=mapped[row]
            available=min(slots-source%slots,128-(source%slots)%128)
            count=1
            while row+count<stop and count<available and mapped[row+count]==source+count:
                count+=1
            result.append((row,source,count))
            row+=count
    return result


def gather_workspace(hidden,quantum):
    if hidden not in (3840,4096) or quantum not in (1,8):
        raise ValueError('Gather arena requires case3/case4 and 1 or 8 rows')
    return hidden*quantum+(quantum*4+31)//32*32


def input_flag(capacity,fragment,worker):
    return (capacity*60+fragment*28+worker)*32


def progress_order(sends,gather_ready,activation_ready,return_ready):
    return ('send' if sends else 'poll',)+tuple(
        name for name,ready in zip(('gather','activate','project'),
                                 (gather_ready,activation_ready,return_ready)) if ready)
