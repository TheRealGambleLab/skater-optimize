import sys
import numpy as np

from numba import njit
from pathlib import Path
from typing import Callable
from importlib import import_module

from formats import Bounds

def getBounds(b:Bounds,n_introns:int,n_txend:int,n_times:int,min_gamma:float=-1.0) -> np.ndarray:
	"""
	getBounds generates an array of bounds for optimizer

	Inputs:
	gene : SKaTERGene object
	min_gamma : lower bound for gamma

	Returns:
	Array of bounds for each parameter optimized in gene
	"""
	G_bounds = [b.gs,b.gb] # Search Space for Gs and Gb
	vspawndrb = [b.spawn,b.drb] # spawn and DRB search space
	vBounds = [b.splice for _ in range(n_introns)]+[b.cleave for _ in range(n_txend)]

	polBounds = [b.elongation for _ in range(n_times-2)]
	if min_gamma>0: alpha = [(b.alpha[0],min_gamma)]
	else: alpha = [b.alpha]
	contamination = [b.contamination,b.contamination] # C, K
	bounds = G_bounds+vspawndrb+vBounds+polBounds+alpha+contamination
	return np.array(bounds)


def getZeroChecker(gene,function_dir:Path) -> Callable[[np.ndarray],bool]:
	"""
	getZeroChecker loads zerochecker based on gene's event definitions
	
	Inputs:
	gene : SKaTERGene object

	Returns:
	zeroCheck : function that returns True if valid and False if parameters return divide by zero error
	"""
	#assert type(gene) == SKaTERGene.Gene
	sys.path.append(str(function_dir.resolve()))
	checkFunctions = [] # [(zeroCheck, v)]
	for x in gene.events:
		mod = import_module(x.code)
		checkFunctions.append((mod.zeroCheck,x.v))
	def zeroCheck(var:np.ndarray) -> bool:
		for x in checkFunctions:
			if not x[0](np.array([var[i+3] for i in x[1]])):
				return False
		return True
	return zeroCheck

def generateGuess(bounds:np.ndarray,zeroCheck:Callable[[np.ndarray],bool],rng:np.random.Generator,guess_G:bool=False,g_value:float=0) -> np.ndarray:
	"""
	generateGuess creates a random guess based on bounds

	Inputs:
	bounds : array of bounds (from getBounds)
	zeroCheck : function to check if parameter set will cause divide by zero error (from getZeroCheck)
	rng : numpy random number generator
	guess_G : optimize G or not (bool, default=False)
	g_value : log10 of value for G (if nor optimized)

	Returns:
	parameter array
	"""
	invalid = True
	counter = 0
	while invalid:
		temp = []
		for x in bounds:
			if 0 < x[0] < 1: temp.append(10**rng.uniform(np.log10(x[0]),np.log10(x[1])))
			else: temp.append(rng.uniform(x[0],x[1]))
		temp = np.array(temp)
		#temp = np.array([np.random.uniform(x[0],x[1]) for x in bounds])
		if zeroCheck(temp): invalid = False
		else: counter += 1
		if counter > 1000: raise(TypeError('Unable to generate valid guess'))
	if not guess_G: temp[0] = g_value
	return temp


@njit(cache = True)
def differential_evo_core(temp:np.ndarray,a:np.ndarray,b:np.ndarray,c:np.ndarray,mutation:float,crossover:np.ndarray,bounds:np.ndarray) -> np.ndarray:
	for i in crossover: # Loop through all crossed over parameters
		guessing = True
		a_new = a[i] + mutation*(b[i]-c[i]) # calculate new value for a[i]
		counter = 0
		while guessing:
			if bounds[i][0] > a_new: 
				a_new = (bounds[i][0] - a_new) + bounds[i][0]
			elif bounds[i][1] < a_new:
				a_new = bounds[i][1] - (a_new - bounds[i][1])
			else: 
				guessing = False	
			if counter > 1000:
				a_new = a[i]
				guessing = False
			counter += 1
		temp[i] = a_new
	return temp

def basicDiffEvo(input_population:np.ndarray,mutation:float,crossover:float,input_bounds:np.ndarray,zeroCheck:Callable[[np.ndarray],bool],rng:np.random.Generator) -> np.ndarray:
	"""
	basicDiffEvo is the standard differential evolution algorithm

	Inputs:
	input_population : input population
	mutation : mutation rate
	crossover : crossover rate
	input_bounds : bounds each paramter (reflect if hit bounds)
	zeroCheck : zeroCheck function
	rng : numpy random number generator

	Returns:
	New generation of parameters
	"""
	population = np.log10(input_population)
	bounds = np.log10(input_bounds)
	pop_count = len(population)
	n_param = len(population[0])
	new = []
	for i in range(pop_count):
		invalid = True
		count = 0
		while invalid:
			a,b,c = i,i,i
			while a == i: a = rng.integers(0,pop_count-1)
			while b == i or b == a: b = rng.integers(0,pop_count-1)
			while c == i or c == b or c == a: c = rng.integers(0,pop_count-1)

			cr = np.arange(n_param)[np.array([x < crossover for x in rng.uniform(size=n_param)])]
			temp = differential_evo_core(np.copy(population[i]),population[a],population[b],population[c],mutation,cr,bounds)
			if zeroCheck(10**temp): invalid = False
			else: count += 1
			if count > 1000: raise TypeError('DE exceeded max attempts')
		new.append(np.array(temp))
	return 10**np.array(new)

"""
def best1bin(population,mutation,crossover,bounds,zeroCheck):
	# takes highest ranked parameter and applies mutations to it only
	pop_count = len(population)
	n_param = len(population[0])
	new = []
	for i in range(pop_count):
		a,b,c = 0,i,i
		while b == i or b == a: b = randint(0,pop_count-1)
		while c == i or c == b or c == a: c = randint(0,pop_count-1)

		cr = np.array([x < crossover for x in np.random.uniform(size=n_param)])
		invalid = True
		count = 0
		while invalid:
			temp = differential_evo_core(deepcopy(population[i]),population[a],population[b],population[c],mutation,cr,bounds)
			if zeroCheck(temp): invalid = False
			else: count += 1
			if count > 1000: 
				temp = population[i] # raise TypeError('DE exceeded max attempts')
				invalid = False
		new.append(np.array(temp))
	return np.array(new)
"""
def convergeStatus(parameters:np.ndarray,param_converge_threshold:list[float]) -> str:
	"""
	convergeStatus returns a string if population is converged 

	Inputs:
	parameters : parameter population
	param_converg_threshold : threshold for convergance for each parameter

	Returns:
	String (T if congeverged, X if converged by wide threshold, F if not converged)	
	"""
	temp_parameters = np.transpose(parameters)
	out_string = ''
	for x in temp_parameters:
		if x[0] != 0:
			score = abs(x - x[0]) / x[0]
			if all(score < param_converge_threshold[1]):
				out_string += 'T'
			elif all(score < param_converge_threshold[0]):
				out_string += 'X'
			else:
				out_string += 'F'
		else:
			if all([i == 0 for i in x]): out_string += 'T'
			else: out_string += 'F'
	return out_string