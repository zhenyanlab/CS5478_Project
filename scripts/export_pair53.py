from export_intercept import export,Path,np,sys
root=Path(sys.argv[1])
key=sys.argv[2]
out=root/'expanded53'/('pair_'+key)
with np.load(root/'expanded53/samples'/('heavy53_'+key+'_repair.npz')) as z:
    for side,prefix in [('failed','failed_'),('corrected','')]:
        path=out/(side+'_source')/(key+'.npz')
        path.parent.mkdir(parents=True)
        np.savez(path,actions=z[prefix+'actions'],post=z[prefix+'post'],opening=10)
        export(root/'heavy53',path,out/side,allow_ground=bool(prefix))
