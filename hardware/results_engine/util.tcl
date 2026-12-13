open_checkpoint C:/fpga_full/fpga_net_rtl/fpga_net/vivado/results/cnn_S_nl/routed.dcp
report_utilization -hierarchical -hierarchical_depth 4 -file C:/fpga_full/util_cnn_S_hier.txt
close_design
open_checkpoint C:/fpga_full/fpga_net_rtl/fpga_net/vivado/results/cnn_M_nl/routed.dcp
report_utilization -hierarchical -hierarchical_depth 4 -file C:/fpga_full/util_cnn_M_hier.txt
close_design
open_checkpoint C:/fpga_full/fpga_zs/vivado/results/snnz_S_p10/routed.dcp
report_utilization -hierarchical -hierarchical_depth 4 -file C:/fpga_full/util_zs_S_hier.txt
close_design
open_checkpoint C:/fpga_full/fpga_zs/vivado/results/snnz_M_p10/routed.dcp
report_utilization -hierarchical -hierarchical_depth 4 -file C:/fpga_full/util_zs_M_hier.txt
close_design