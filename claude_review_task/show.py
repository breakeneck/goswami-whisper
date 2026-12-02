import sys,glob
i,n=sys.argv[1],int(sys.argv[2])
N=len(glob.glob(f'work/{i}.c[0-9]*.txt'))
lens=[len(open(f'work/{i}.c{k}.txt').read()) for k in range(N)]
tot=sum(lens); w=open(f'work/{i}.wh.txt').read()
s=int(sum(lens[:n])/tot*len(w))-200; e=int(sum(lens[:n+1])/tot*len(w))+200
print(open(f'work/{i}.c{n}.txt').read()); print('======WH'); print(w[max(0,s):e])
open(f'work/{i}.seen{n}','w').write('1')
