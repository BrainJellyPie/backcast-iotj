from attack import *
S=np.load('../lcl_seen.npy');S=S[np.random.default_rng(0).permutation(len(S))];sets,val=torch.load('t11.pt');t=time.time()
def ev(n,tag):
    for k,z in val.items(): xv,yv,u,v,m,b,c=z;mu,br=apply_refiner(n,yv,u,v,m,b,c);print(tag,k,'start %.4f refined %.4f'%(nmae(torch.exp(u)-c,xv).mean(),nmae(torch.exp(mu)-c,xv).mean()),'z %.2f'%((torch.log(xv+c)-mu)/br).std().item(),'%.0fs'%(time.time()-t),flush=True)
mode=sys.argv[1]
if mode=='a':
    n=train_refiner(list(sets.values()),2000);torch.save(n.state_dict(),'ref_all.pt');ev(n,'all')
else:
    n=train_refiner([sets['dlinear'],sets['mlp']],1300);ev(n,'dl+mlp (patchtst unseen)');n=train_refiner([sets['patchtst']],1300);ev(n,'patchtst only')
