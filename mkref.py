from common import *
for a in sys.argv[2:]: t=time.time();build_refiner(sys.argv[1],int(a));print(sys.argv[1],a,'done %.0fs'%(time.time()-t),flush=True)
