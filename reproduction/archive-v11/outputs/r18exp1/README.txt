Experiment 1 • Symbolic documents on the eight stored trees

Figure 4 shows model 1. The selection rule was recorded after the earlier model 2 profile had been examined and before the other autoencoder results were obtained. The eight trees and underlying document collections had already been specified. The rule selects the lowest numbered tree with strictly increasing median reconstruction MSE and mean classification accuracy at all four successive LCA levels. The figure is an illustration selected for this joint property. The file evidence/screen_profiles.csv gives both outcomes on all eight trees, including the earlier model 2.

Rebuild the selected figure and its numerical table with Python and Matplotlib:

    python plot_exp1.py

Run the following command to reselect the illustration from all measured records and re-stage its inputs, using the corresponding folders in the research workspace:

    python assemble_selected.py ../r18ae ../rev14_screen

For each level the left panel plots the base-ten logarithm of the median of the directional transfer MSEs. Each source autoencoder uses only its source collection, including its own early-stopping validation. The 100 documents in each target collection are independent of those used to fit that source's autoencoder. The right panel gives the unweighted mean of the held-out accuracies of unordered leaf-pair classifiers, each with 20 independent test examples per class. The shading shows the empirical interquartile range over the classification tasks. Adjacent points are connected without altering their measured values.

Each of the 32 collection digests for model 1 was matched to the classification records before reconstruction. Three prespecified directional scores were independently checked using the native evaluation entry point. Task records, collection hashes, validation checks and selection rules are under evidence/.
