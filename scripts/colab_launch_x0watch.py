import os, subprocess, sys
p=subprocess.Popen([sys.executable,'/content/link-param.py'], stdout=open('/content/x0watch.out','w'), stderr=subprocess.STDOUT, start_new_session=True,
 env={**os.environ,'LINK_TAG':'x0watch','LINK_CONFIG':'cifar10_rat_latent_w256_4l_x0norm_monitor_10k'})
print('launched',p.pid,flush=True)
