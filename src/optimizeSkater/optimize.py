import pickle
import logging
import numpy as np
import multiprocessing as mp

from typing import cast
from pathlib import Path
from typing import Callable
from functools import partial
from formats import OptimizerPopulation, OptimizerSolution

from .evolve import generateGuess,  basicDiffEvo, convergeStatus
from .core import calc_score, RssProperties

_rss_properties: RssProperties | None = None

def worker_init(prop:RssProperties):
	global _rss_properties
	_rss_properties = prop

def worker_rss(parameters:np.ndarray) -> float:
	global _rss_properties
	if _rss_properties is None:
		raise Exception('Worker not initialized with RssProperties')
	return calc_score(parameters,_rss_properties)

class ParameterEvolution:
	"""
	ParameterEvolution holds the entire array of parameters as the optimizer evolves

	Functions:
	__init__ : initializes variable with set of parameters
	addGen : adds a new generation of parameters to class
	"""
	def __init__(self,parameters,times,scores):
		n_population = len(parameters)
		self.times = np.copy(times)
		self.gen = [np.zeros(n_population)]
		self.scores = [np.copy(scores)]
		self.Gs = [np.copy(parameters[:,0])]
		self.Gb = [np.copy(parameters[:,1])]
		self.vn = [np.copy(parameters[:,2])]
		self.vb = [np.copy(parameters[:,3])]
		self.v = [np.copy(parameters[:,4:-1*len(times)])]
		self.pol = [np.copy(parameters[:,-1*len(times):-2])]
		self.k = [np.copy(parameters[:,-2])]
		self.c = [np.copy(parameters[:,-1])]
	
	def addGen(self,parameters,generation,scores):
		n_population = len(parameters)
		if type(self.gen) == list and type(self.scores) == list and type(self.Gs) == list and type(self.Gb) == list and type(self.vn) == list and type(self.vb) == list and type(self.v) == list and type(self.pol) == list and type(self.k) == list and type(self.c) == list:
			self.gen.append(np.zeros(n_population)+generation)
			self.scores.append(np.copy(scores))
			self.Gs.append(np.copy(parameters[:,0]))
			self.Gb.append(np.copy(parameters[:,1]))
			self.vn.append(np.copy(parameters[:,2]))
			self.vb.append(np.copy(parameters[:,3]))
			self.v.append(np.copy(parameters[:,4:-1*(len(self.times))]))
			self.pol.append(np.copy(parameters[:,-1*(len(self.times)):-2]))
			self.k.append(np.copy(parameters[:,-2]))
			self.c.append(np.copy(parameters[:,-1]))
		else: raise Exception('ParameterEvolution already concatenated, cannot add generation')
	def concat(self):
		self.gen = np.concatenate(self.gen)
		self.scores = np.concatenate(self.scores)
		self.Gs = np.concatenate(self.Gs)
		self.Gb = np.concatenate(self.Gb)
		self.vn = np.concatenate(self.vn)
		self.vb = np.concatenate(self.vb)
		self.v = np.concatenate(self.v)
		self.pol = np.concatenate(self.pol)
		self.k = np.concatenate(self.k)
		self.c = np.concatenate(self.c)

def optimize(optimizer_population_path:Path,gene_prop:OptimizerSolution,bounds:np.ndarray,zeroCheck:Callable[[np.ndarray],bool],rss_prop:RssProperties,config:dict)  -> tuple[OptimizerSolution,ParameterEvolution]:
	logger = logging.getLogger('__main__')

	# Gather optimization properties
	pop_size:int = config['optimizer']['pop_size']
	max_iter:int = config['optimizer']['max_iter']
	min_iter:int = config['optimizer']['min_iter']
	min_score:int = config['optimizer']['min_score']
	parallel_task:bool = config['optimizer']['parallel']
	track_evolution:bool = config['optimizer']['track_evolution']
	crossover:float = config['optimizer']['crossover']
	mutation_lower:float = config['optimizer']['mutation'][0]
	mutation_upper:float = config['optimizer']['mutation'][1]
	save_state:int = config['optimizer']['save_state']

	# Perform basic logic checks
	if pop_size < 4: raise Exception('Invalid pop_size')
	if max_iter < 1: raise Exception('Invalid max_iter')
	if min_iter >= max_iter: raise Exception('Invalid min_iter and max_iter')
	if min_score <= 0: raise Exception('Invalid min_score')
	if crossover < 0 or crossover > 1: raise Exception('Invalid crossover rate')
	if mutation_lower < 0: raise Exception('Invalid mutation rate')
	if mutation_lower > mutation_upper: raise Exception('Invalid mutation rate')

	# Initialize functions
	rss = partial(calc_score,props=rss_prop)
	if parallel_task: pool = mp.Pool(initargs=(rss_prop,),initializer=worker_init)

	# Check if previous round concluded
	try:
		with open(optimizer_population_path,'rb') as fb:
			optimizer_file:OptimizerPopulation = pickle.load(fb)
		seed:int = optimizer_file.seed
		init_gen:int = optimizer_file.generation
		scores:np.ndarray = optimizer_file.scores
		parameters:np.ndarray = optimizer_file.parameters
		rng:np.random.Generator = optimizer_file.rng
		logger.debug(f"load population at gen {init_gen}")
		if track_evolution:
			logger.warning('Optimization closed unexpectedly. Population plots will be incomplete.')
		init_gen += 1
		i = init_gen
	except (FileNotFoundError, PermissionError, TimeoutError, EOFError, pickle.UnpicklingError, ImportError, TypeError, AttributeError):
		init_gen = 0

		# Get initial seed
		if isinstance(config['optimizer']['seed'],int) and not isinstance(config['optimizer']['seed'],bool): seed = config['optimizer']['seed']
		else: seed = cast(int,np.random.SeedSequence().entropy)
		logger.info(f"seed:\t{seed}")

		# Initalize random number generator
		rng = np.random.default_rng(seed)

		# Get first guess
		parameters = np.array([generateGuess(bounds,zeroCheck,rng) for _ in range(pop_size)])
		logger.debug('built initial population')

		# Calculate first scores
		scores = np.ones(len(parameters))*np.inf
		if parallel_task:
			for j,s in enumerate(pool.map(worker_rss,parameters)):
				scores[j] = s
		else:
			for j in range(len(parameters)):
				scores[j] = rss(parameters[j])
		logger.debug('scored population')

	# Find best scores
	idx = np.argsort(scores)
	parameters_sorted = parameters[idx]
	scores_sorted = scores[idx]
	init_score = scores_sorted[0]

	if track_evolution:
		parameter_tracker = ParameterEvolution(parameters_sorted,config['experimental']['times'],scores_sorted)

	# Generation Loop
	for i in range(init_gen,max_iter):
		# Check for exit condition
		if (i > min_iter) and ((max(scores_sorted) - min(scores_sorted)) < min_score):
			break

		# Mutate based on scores
		f = rng.uniform(mutation_lower,mutation_upper)
		parameters = basicDiffEvo(parameters_sorted,f,crossover,bounds,zeroCheck,rng)
		
		# Calculate new RSS
		scores = np.ones(len(parameters))*np.inf
		if parallel_task:
			for j,s in enumerate(pool.map(worker_rss,parameters)):
				scores[j] = s
		else:
			for j in range(len(parameters)):
				scores[j] = rss(parameters[j])

		# Replace if new parameters are better
		for j in range(pop_size):
			if np.isnan(scores[j]) or scores_sorted[j] < scores[j]:
				scores[j] = scores_sorted[j]
				parameters[j] = parameters_sorted[j]

		# Find best scores
		idx = np.argsort(scores)
		parameters_sorted = parameters[idx]
		scores_sorted = scores[idx]
		
		# Save Optimizer State
		if save_state != 0:
			if (i % save_state) == 0:
				logger.debug(f"gen #{i}")
				optimizer_file = OptimizerPopulation(seed,i,scores_sorted,parameters_sorted,rng)
				with open(optimizer_population_path,'wb') as fb:
					pickle.dump(optimizer_file,fb)
		if track_evolution:
			parameter_tracker.addGen(parameters_sorted,i,scores_sorted)
	
	logger.debug('optimizer done')
	if parallel_task:
		pool.close()
		pool.join()
		logger.debug('Pool shutdown')
	logger.debug(f"{round(init_score,2)}\t->\t{round(scores_sorted[0],2)}")

	status = convergeStatus(parameters_sorted,config['optimizer']['param_converge_threshold'])

	# Return optimization
	gene_prop.gen = i
	gene_prop.seed = seed
	gene_prop.status = status
	gene_prop.scores = scores_sorted[0]
	gene_prop.parameters = parameters_sorted[0]
	if not track_evolution:
		parameter_tracker = ParameterEvolution(parameters_sorted,config['experimental']['times'],scores_sorted)

	return gene_prop, parameter_tracker