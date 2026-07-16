import os
import time
import yaml
import pickle
import logging

from pathlib import Path

from formats import OptimizerSolution

from .optimize import optimize
from .initialize import initialize

def optimizeGene(config_path:Path,gene_name:str,run_name:int) -> OptimizerSolution:
	logger = logging.getLogger('__main__')

	logger.info(f"Job:\t{os.environ.get('SLURM_JOB_ID', None)}")
	logger.info(f"Gene:\t{gene_name}")
	logger.info(f"Run:\t{run_name}")

	start = time.time()
	
	# Parse config file
	with open(config_path,'r') as file:
		config:dict = yaml.safe_load(file)

	# Get gene log file
	main_dir = Path(config['output']['directory'])
	temp_dir = main_dir/'temp'
	out_dir = main_dir/'out'
	out_dir.mkdir(exist_ok=True)
	optimizer_population_path = temp_dir/f"{gene_name}_{run_name}.obj"
	if config['output']['debug']: logger.setLevel('DEBUG')

	# Check if output of job already exists
	gene_out_path = out_dir / f"{gene_name}_{run_name}.obj"
	if gene_out_path.exists():
		# Check if all paths are done
		logger.info('Already solved')
		# Attempt to read output file
		with open(gene_out_path,'rb') as fb:
			solution:OptimizerSolution = pickle.load(fb)

	else:
		# Iniitalize gene
		gene_prop_dict,bounds,zeroCheck,rss_prop = initialize(config,temp_dir/f"{gene_name}.gene")
		
		# Run optimizer
		solution,parameter_tracker = optimize(optimizer_population_path,gene_prop_dict,bounds,zeroCheck,rss_prop,config)
		with open(gene_out_path,'wb') as fb: pickle.dump(solution,fb)

		# Create output plots
		if config['output']['converge_plot'] or config['output']['fit_plot']:
			from optimizeSkater.plot import evolutionPlot

			plot_path = out_dir/f"{gene_name}{run_name}"
			plot_path.mkdir(parents=True,exist_ok=True)

			# Plot parameter convergance
			evolutionPlot(parameter_tracker,plot_path,plot_path.stem)
			logger.debug('Parameter Plot')

	# Create model of final coverage
	if config['output']['fit_plot']:
		from formats import SkaterData
		from .core import model_cov, model_jct
		from optimizeSkater.plot import combinedPlot, junctionalPlot

		plot_path = out_dir/f"{gene_name}{run_name}"
		plot_path.mkdir(parents=True,exist_ok=True)
		
		with open(temp_dir/f"{gene_name}.gene",'rb') as fb:
			gene:SkaterData = pickle.load(fb)
		# Rebuild RSS properties for saved solutions. This also imports the
		# configured equation modules needed by model_cov and model_jct.
		_,_,_,rss_prop = initialize(config,temp_dir/f"{gene_name}.gene")
		c = model_cov(solution.parameters,rss_prop)
		
		combinedPlot(gene,plot_path/'coverage.pdf',rss_prop.timepoints,{'model':c})
		logger.debug('Coverage Plot')
		j = model_jct(solution.parameters,rss_prop)
		junctionalPlot(gene,plot_path/'jct.pdf',rss_prop.timepoints,{'model':j})
		logger.debug('Junction Plots')

	logger.debug('Saved output')

	# Delete Optimizer Save-states
	Path(optimizer_population_path).unlink(missing_ok=True)

	# Print total change in score
	logger.info(f"time spent:\t{time.time() - start}")
	
	# Print RSS
	return solution
