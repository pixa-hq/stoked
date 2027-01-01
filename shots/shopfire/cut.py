"""python3 shots/shopfire/cut.py OUT.mp4   (from the top folder; reads the film as film/06_smoketown.mp4)"""
# 24 fps square-pixel clip from 6.55 s; tape dropouts replaced by the nearest clean frame.
import subprocess, sys
bad={167,193,194,246,269,274,308,336,340}
S=6.55
idx=[]
for i in range(144):
    k=round((S+i/24)*29.97002997); 
    while k in bad or k>377: k-=1
    idx.append(k)
print(idx[-1], len(idx))
r=subprocess.run("ffmpeg -v error -i film/06_smoketown.mp4 -vf scale=960:720:flags=lanczos -f rawvideo -pix_fmt rgb24 -",shell=True,capture_output=True).stdout
n=960*720*3
p=subprocess.Popen("ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s 960x720 -r 24 -i - -c:v libx264 -crf 8 -pix_fmt yuv420p".split() + [sys.argv[1]],stdin=subprocess.PIPE)
for k in idx: p.stdin.write(r[k*n:(k+1)*n])
p.stdin.close();p.wait()
