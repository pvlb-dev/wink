import subprocess, sys
log = open('/content/wink-launch.out', 'w')
p = subprocess.Popen([sys.executable, '/content/link-param.py'],
                     stdout=log, stderr=subprocess.STDOUT,
                     start_new_session=True,
                     env={**__import__('os').environ,
                          'LINK_TAG': 'x0launch',
                          'LINK_CONFIG': 'cifar10_rat_latent_w256_4l_x0norm_fast_10k'})
print('launched', p.pid, flush=True)
