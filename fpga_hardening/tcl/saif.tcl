# Record the switching activity of every net under the variant for 2,000 cycles.
open_saif act.saif
log_saif [get_objects -r /tb_power/dut/*]
run 20400 ns
close_saif
quit
