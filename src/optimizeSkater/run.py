import os
import time
import yaml
import pickle
import logging
import numpy as np

from pathlib import Path

from formats import OptimizerSolution

from .optimize import initialize_optimization_properties, optimize

def optimizeGene(config_path:Path,gene_name:str,run_name:int) -> OptimizerSolution:
	logger = logging.getLogger('__main__')

	logger.info(f"Job:\t{os.environ.get('SLURM_JOB_ID', None)}")
	logger.info(f"Gene:\t{gene_name}")
	logger.info(f"Run:\t{run_name}")

	start = time.time()
	
	# Parse config file
	with open(config_path,'r') as file:
		config = yaml.safe_load(file)

	# Get gene log file
	main_dir = Path(config['output']['directory'])
	temp_dir = main_dir/'temp'
	out_dir = main_dir/'out'
	if config['output']['debug']: logger.setLevel('DEBUG')

	# Check if output of job already exists
	gene_out_path = out_dir / f"{gene_name}_{run_name}.obj"
	if gene_out_path.exists():
		# Check if all paths are done
		logger.info('Already solved')
		# Attempt to read output file
		with open(gene_out_path,'rb') as fb:
			solution:OptimizerSolution = pickle.load(fb)
		return solution

	gene_prop_dict,bounds,zeroCheck,rss = initialize_optimization_properties(config,temp_dir/f"{gene_name}.gene")
	
	# Run optimizer
	optimizer_population_path = temp_dir/f"{gene_name}_{run_name}.obj"
	solution,parameter_tracker = optimize(optimizer_population_path,gene_prop_dict,bounds,zeroCheck,rss,config)
	with open(gene_out_path,'wb') as fb: pickle.dump(solution,fb)

	# Create output plots
	if config['output']['converge_plot'] or config['output']['fit_plot']:
		from optimizeSkater.plot import evolutionPlot, combinedPlot, plot_config

		plot_path = out_dir/f"{gene_name}{run_name}"
		plot_path.mkdir(parents=True,exist_ok=True)

		# Plot parameter convergance
		if config['output']['converge_plot']:
			evolutionPlot(parameter_tracker,plot_path,plot_path.stem)
			del parameter_tracker
			logger.debug('Parameter Plot')

		# Create model of final coverage
		if config['output']['fit_plot']:
			from formats import Gene
			from optimizeSkater.gene import modelCoverage
			with open(temp_dir/f"{gene_name}.gene",'rb') as fb:
				gene:Gene = pickle.load(fb)
			model = modelCoverage(gene,np.array(config['experimental']['beta']),np.array(config['experimental']['gamma']),solution.parameters,Path(config['files']['function_directory']),zero_minus=config['initialize']['zero_minus'],unreleased=config['initialize']['unreleased'])

			combinedPlot(gene,config['experimental']['beta'],plot_path/'coverage.png',plot_config,{'model':model})
			logger.debug('Coverage Plot')

	logger.debug('Saved output')

	# Delete Optimizer Save-states
	Path(optimizer_population_path).unlink(missing_ok=True)

	# Print total change in score
	logger.info(f"time spent:\t{time.time() - start}")
	
	# Print RSS
	return solution