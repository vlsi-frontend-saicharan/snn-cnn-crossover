open_checkpoint C:/fpga_full/fpga_net_rtl/fpga_net/vivado/results/cnn_S_nl/routed.dcp
set f [open C:/fpga_full/dsp_cnn_S.txt w]
foreach c [get_cells -hier -filter {REF_NAME =~ DSP48E2*}] {puts $f [get_property NAME $c]}
close $f