import pickle
import logging
import numpy as np
import multiprocessing as mp

from typing import cast
from pathlib import Path
from typing import Callable
from functools import partial
from formats import Bounds, OptimizerPopulation, OptimizerSolution

from .core import rss, RssProperties
from .gene import Gene
from .initialize import checkNT, initialize_tuple, getCoverage
from .evolve import getBounds, getZeroChecker,  generateGuess,  basicDiffEvo, convergeStatus

_rss_properties: RssProperties | None = None

def worker_init(prop:RssProperties):
	global _rss_properties
	_rss_properties = prop

def worker_rss(parameters:np.ndarray) -> float:
	global _rss_properties
	if _rss_properties is None:
		raise Exception('Worker not initialized with RssProperties')
	return rss(parameters,_rss_properties.timepoints,_rss_properties.eventParameters,_rss_properties.covParameters,_rss_properties.beta,_rss_properties.zero_minus,_rss_properties.unreleased,_rss_properties.likelihood)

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

def initialize(gene:Gene,config:dict,bound:Bounds=Bounds()) -> tuple[np.ndarray,Callable[[np.ndarray],bool],RssProperties]:
	logger = logging.getLogger('__main__')
	
	gamma = np.array(config['experimental']['gamma'])
	beta = np.array(config['experimental']['beta'])
	time = np.array(config['experimental']['times'])

	bounds = getBounds(bound,len(gene.introns),len(gene.txend),len(time))
	logger.debug('loaded bounds')
	
	zeroCheck = getZeroChecker(gene,Path(config['files']['function_directory']))
	logger.debug('loaded zerochecker')
	
	valid_nt = checkNT(gene,beta,config['initialize']['window_size'],config['initialize']['mask'])
	logger.debug('loaded nucleotides')

	eventParameters = initialize_tuple(gene,valid_nt,Path(config['files']['function_directory']),config['initialize']['nt_step'],(config['parser']['tes']['downstream'] != 0)) # Find event parameters
	logger.debug('loaded parameters')
			
	covParameters = getCoverage(gene,beta,gamma,np.array([n for i in eventParameters for j in i.nt for n in j]),config['initialize']['coverage_modifier'],config['initialize']['junctional_modifier'])

	logger.debug('loaded coverage')
	
	rss_prop = RssProperties(timepoints=covParameters.timepoints,eventParameters=eventParameters,covParameters=covParameters,beta=beta,zero_minus=config['initialize']['zero_minus'],unreleased=config['initialize']['unreleased'],likelihood=config['initialize']['likelihood_score'])

	return bounds,zeroCheck,rss_prop

def initialize_optimization_properties(config:dict,gene_path:Path,bound:Bounds=Bounds()) -> tuple[OptimizerSolution,np.ndarray,Callable[[np.ndarray],bool],RssProperties]:
	logger = logging.getLogger('__main__')

	logger.debug('initialized')

	with open(gene_path,'rb') as fb:
		gene:Gene = pickle.load(fb)
	logger.debug('loaded gene')

	bounds,zeroCheck,rss_prop = initialize(gene,config,bound)

	# Get save parameters
	# NOTE: gene.txend and gene.introns are both sorted by SKaTERGene during definition, so they correctly in the order of the parameters.
	if gene.strand == '+':
		tss = gene.start
		tes = [x + gene.start for x in gene.txend]
		introns = [(x[0]+gene.start,x[1]+gene.start) for x in gene.introns]
	else:
		tss = gene.stop
		tes = [gene.stop - x for x in gene.txend]
		introns = [(gene.stop-x[1],gene.stop-x[0]) for x in gene.introns]
	downstream = gene.bonus
	gene_prop = OptimizerSolution(gene.name,gene.chr,gene.strand,tss,tes,downstream,introns,-1,0,np.nan,'',np.array([]))
	return gene_prop,bounds,zeroCheck,rss_prop

def optimize(optimizer_population_path:Path,gene_prop:OptimizerSolution,bounds:np.ndarray,zeroCheck:Callable[[np.ndarray],bool],rss_prop:RssProperties,config:dict)  -> tuple[OptimizerSolution,ParameterEvolution]:
	logger = logging.getLogger('__main__')

	# Initialize functions
	local_rss = partial(rss,timepoints=rss_prop.timepoints,eventParameters=rss_prop.eventParameters,covParameters=rss_prop.covParameters,beta=rss_prop.beta,zero_minus=rss_prop.zero_minus,unreleased=rss_prop.unreleased,likelihood=rss_prop.likelihood)
	if config['optimizer']['parallel']: pool = mp.Pool(initargs=(rss_prop,),initializer=worker_init)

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
	except (FileNotFoundError, PermissionError, TimeoutError, EOFError, pickle.UnpicklingError, ImportError, TypeError, AttributeError):
		init_gen = 0

		# Get initial seed
		if isinstance(config['optimizer']['seed'],int) and not isinstance(config['optimizer']['seed'],bool): seed = config['optimizer']['seed']
		else: seed = cast(int,np.random.SeedSequence().entropy)
		logger.info(f"seed:\t{seed}")

		# Initalize random number generator
		rng = np.random.default_rng(seed)

		# Get first guess
		parameters = np.array([generateGuess(bounds,zeroCheck,rng,config['initialize']['g_guess'],config['initialize']['g_value']) for _ in range(config['optimizer']['pop_size'])])
		
		logger.debug('built initial population')

		# Calculate first scores
		scores = np.ones(len(parameters))*np.inf
		if config['optimizer']['parallel']:
			for j,s in enumerate(pool.map(worker_rss,parameters)):
				scores[j] = s
		else:
			for j in range(len(parameters)):
				scores[j] = local_rss(parameters[j])

		logger.debug('scored population')
		
	# Find best scores
	idx = np.argsort(scores)
	parameters_sorted = parameters[idx]
	scores_sorted = scores[idx]
	init_score = scores_sorted[0]

	if config['optimizer']['track_evolution']:
		parameter_tracker = ParameterEvolution(parameters_sorted,config['experimental']['times'],scores_sorted)

	# Generation Loop
	for i in range(init_gen,config['optimizer']['max_iter']):
		# Check for exit condition
		if (i > config['optimizer']['min_iter']) and ((max(scores_sorted) - min(scores_sorted)) < config['optimizer']['min_score']):
			break

		# Mutate based on scores
		f = rng.uniform(config['optimizer']['mutation'][0],config['optimizer']['mutation'][1])
		parameters = basicDiffEvo(parameters,f,config['optimizer']['crossover'],bounds,zeroCheck,rng)
		
		# Calculate new RSS
		scores = np.ones(len(parameters))*np.inf
		if config['optimizer']['parallel']:
			for j,s in enumerate(pool.map(worker_rss,parameters)):
				scores[j] = s
		else:
			for j in range(len(parameters)):
				scores[j] = local_rss(parameters[j])

		# Replace if new parameters are better
		for j in range(config['optimizer']['pop_size']):
			if np.isnan(scores[j]) or scores_sorted[j] < scores[j]:
				scores[j] = scores_sorted[j]
				parameters[j] = parameters_sorted[j]

		# Find best scores
		idx = np.argsort(scores)
		parameters_sorted = parameters[idx]
		scores_sorted = scores[idx]
		if config['optimizer']['track_evolution']:
			parameter_tracker.addGen(parameters_sorted,i,scores_sorted)

		
		# Save Optimizer State
		if config['optimizer']['save_state'] != 0:
			if (i % config['optimizer']['save_state']) == 0:
				logger.debug(f"gen #{i}")
				optimizer_file = OptimizerPopulation(seed,i,scores_sorted,parameters_sorted,rng)
				with open(optimizer_population_path,'wb') as fb:
					pickle.dump(optimizer_file,fb)
		if config['optimizer']['track_evolution']:
			parameter_tracker.addGen(parameters_sorted,i,scores_sorted)
	
	logger.debug('optimizer done')
	if config['optimizer']['parallel']:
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
	if not config['optimizer']['track_evolution']:
		parameter_tracker = ParameterEvolution(parameters_sorted,config['experimental']['times'],scores_sorted)

	return gene_prop, parameter_tracker