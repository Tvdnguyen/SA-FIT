# Bitstream and hardware handoff of the FPGA replay design for a PYNQ-Z2
# (Zynq-7020, xc7z020clg400-1): the Zynq processing system drives fv_top over
# M_AXI_GP0 at 0x43C00000 (2 MB), clocked by FCLK_CLK0.
#
# The processing-system settings other than the AXI port and FCLK0 keep their
# defaults: PYNQ programs only the programmable logic when it loads the
# bitstream, and takes the clock from the .hwh written next to it.
#
# vivado -mode batch -source build_pynq.tcl -tclargs \
#   <out_dir> <name> <df 0|1|2> <rows> <cols> <depth> <fclk_mhz> <threads> <rtl files...>

set out     [lindex $argv 0]
set name    [lindex $argv 1]
set df      [lindex $argv 2]
set rows    [lindex $argv 3]
set cols    [lindex $argv 4]
set depth   [lindex $argv 5]
set fclk    [lindex $argv 6]
set threads [lindex $argv 7]
set srcs    [lrange $argv 8 end]
set acc     [expr {[info exists ::env(ACC_BITS)] ? $::env(ACC_BITS) : 32}]

set_param general.maxThreads $threads
set part xc7z020clg400-1
file mkdir $out

create_project fvp ./proj -part $part -force
add_files -norecurse $srcs
update_compile_order -fileset sources_1

create_bd_design fv
set ps_vlnv [lindex [lsort [get_ipdefs -all xilinx.com:ip:processing_system7:*]] end]
set ps [create_bd_cell -type ip -vlnv $ps_vlnv ps7]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
  -config {make_external "FIXED_IO, DDR" Master "Disable" Slave "Disable"} $ps
set_property -dict [list \
  CONFIG.PCW_USE_M_AXI_GP0 {1} \
  CONFIG.PCW_EN_CLK0_PORT {1} \
  CONFIG.PCW_EN_RST0_PORT {1} \
  CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $fclk] $ps

create_bd_cell -type module -reference fv_top fv0
set_property -dict [list CONFIG.DF $df CONFIG.PE_ROWS $rows CONFIG.PE_COLS $cols CONFIG.DEPTH $depth CONFIG.ACC_BITS $acc] \
  [get_bd_cells fv0]

apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
  Master {/ps7/M_AXI_GP0} Slave {/fv0/s_axi} \
  Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} \
  intc_ip {New AXI Interconnect} master_apm {0}] [get_bd_intf_pins fv0/s_axi]

assign_bd_address
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps7/Data]] {
  set_property offset 0x43C00000 $seg
  set_property range 2M $seg
}

validate_bd_design
save_bd_design

set wrapper [make_wrapper -files [get_files fv.bd] -top]
add_files -norecurse $wrapper
set_property top fv_wrapper [current_fileset]
update_compile_order -fileset sources_1
generate_target all [get_files fv.bd]

launch_runs synth_1 -jobs $threads
wait_on_run synth_1
launch_runs impl_1 -to_step write_bitstream -jobs $threads
wait_on_run impl_1
open_run impl_1

report_utilization -file $out/${name}_util.txt
report_timing_summary -max_paths 5 -file $out/${name}_timing.txt
set bit [lindex [glob ./proj/fvp.runs/impl_1/*.bit] 0]
file copy -force $bit $out/${name}.bit
set hwh [lindex [glob -nocomplain ./proj/fvp.gen/sources_1/bd/fv/hw_handoff/fv.hwh ./proj/fvp.srcs/sources_1/bd/fv/hw_handoff/fv.hwh] 0]
file copy -force $hwh $out/${name}.hwh

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set fh [open $out/${name}_result.json w]
puts $fh "{\"name\": \"$name\", \"df\": $df, \"rows\": $rows, \"cols\": $cols, \"depth\": $depth, \"fclk_mhz\": $fclk, \"wns_ns\": $wns, \"base\": \"0x43C00000\"}"
close $fh
