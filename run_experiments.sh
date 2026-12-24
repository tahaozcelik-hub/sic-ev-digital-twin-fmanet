#!/bin/bash
# Experiments of the paper in the order in which they were run. Each line can be run on its own;
# finished runs are skipped. Needs data/raw (simulations) for the build steps or data/ds (release archive).
cd "$(dirname "$0")"
P="${PROCS:-5}"
LAT="lat_0.25,lat_0.5,lat_1,lat_2,lat_3,lat_5,lat_8"
ALL="dev blind healthy_extra severity transfer_fsw transfer_deadtime transfer_device transfer_range compound transfer_ctrl transfer_machine"

python py/build_dataset.py --tag base --sets $ALL            # sensor layer and features
python py/validate_population.py $ALL                        # energy balance and reduced-order model audit
python py/device_temps.py $ALL
python py/gate_bound.py blind
python py/exp.py --exp main --procs $P                       # 20 models x 3 tiers x 5 seeds
python py/stress.py
for g in window latency sampling augment robust thermal; do python py/variants.py $g --procs $P; done
python py/exp.py --exp variant:w06,w09,w12,s2,s5 --procs $P                          # window length
python py/exp.py --exp latency:lat_train2:$LAT --procs $P                            # detection latency
python py/exp.py --exp variant:adc50,adc100,aaf20,aaf0,aaf2o40,off03 --procs $P      # sampling scheme
python py/exp.py --exp datasize --procs $P
python py/exp.py --exp robust:n2,n4,o2,o3,emi5,emi15,tm_m10,tm_m5,tm_m2,tm_p2,tm_p5,tm_p10 --procs $P
python py/exp.py --exp robust_aug:n2,n4,o2,o3,emi5,emi15 --procs $P
python py/fewshot.py --procs $P                              # recalibration and fine-tuning on the shifted sets
python py/cost.py base                                       # on an idle machine
python py/make_all.py                                        # tables, numbers, figures
