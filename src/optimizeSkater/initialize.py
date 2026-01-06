import sys
import numpy as np

from pathlib import Path
from copy import deepcopy
from importlib import import_module

from formats import Gene

from .core import CovProperties,EventProperties

def splitIntervals(ntUsed,critPoint):
	"""
	splitIntervals divides ntUsed up based on the location of critPoints

	Inputs:
	ntUsed : list of nucleotides used
	critPoint : list of critPoint tuples

	Returns:
	dictionary of interval name to numpy array of nucleotides included
	"""
	temp = {}
	zone = 0
	zoneNames = [critPoint[0][1]+str(critPoint[0][2])] + [critPoint[i-1][1]+str(critPoint[i-1][2])+critPoint[i][1]+str(critPoint[i][2]) for i in range(1,len(critPoint))]
	for name in zoneNames: temp[name] = []
	for n in ntUsed:
		flag = True
		while flag:
			if n < critPoint[zone][0]: # position is in zone
				temp[zoneNames[zone]].append(n)
				flag = False
			else:
				zone += 1
				if zone > len(critPoint):
					KeyError('Max position exceeded')
	# Convert to np array of np array
	output = {}
	for k in temp.keys():
		output[k] = np.array(temp[k])
	return output

def get_intervals(start,stop,crit_points,window_size):
	"""
	get_intervals splits a array based on crit_points and window size

	Inputs:
	start : start for array
	stop : stop for array
	crit_points : break points to split up intervals
	window_size : window size

	Returns:
	List of start/stop sites for each interval
	"""
	crit = [start] + [x for x in crit_points if start < x < stop] + [stop]
	crit.sort()
	#output = [[valid[i-1],valid[i]] for i in range(1,len(valid))]
	output = []
	for i in range(1,len(crit)):
		if crit[i] - crit[i-1] > window_size:
			n_segments = (crit[i] - crit[i-1]) // window_size
			length = (crit[i] - crit[i-1]) // (n_segments+1)	
			for j in range(n_segments):
				output.append([crit[i-1] + length*j,crit[i-1] + length*(j+1)])
			output.append([crit[i-1] + length*(n_segments),crit[i]])
		else:
			output.append([crit[i-1],crit[i]])
	return output

def checkNT(gene,beta,window_size,mask):
	"""
	checks if nucleotides are valid

	Inputs:
	gene : SKaTERGene object
	beta : weights for each timepoint (beta)
	window_size : size of sliding variance window
	mask : number of nucleotides downstream of the TSS to mask

	Returns:
	numpy array of valid nucleotides (bool)
	"""

	output = np.zeros(len(gene.cov[0]))
	temp_cov = np.transpose(gene.cov)*beta
	for event in gene.events:
		# Block duplicate crit points
		local_crit = set([x[0] for x in event.critPoint])
		if event.basic:
			#print(local_crit)
			intervals = []
			for start,stop in zip(event.start,event.stop):
				intervals.extend(get_intervals(start,stop,local_crit,window_size))
		else:
			intervals = get_intervals(event.start,event.stop,local_crit,window_size)
			
		for subevent in intervals:
			local_cov = temp_cov[subevent[0]:subevent[1]]
			local_var = np.var(local_cov,1)
			avg = np.average(local_var)
			for x,i in zip(local_var,range(subevent[0],subevent[1])):
				if x < avg: output[i] = -1
				else: output[i] = 1 
	
	for i in range(mask):
		output[i] = -1
	return output > 0

def initialize_tuple(gene,valid_nt:np.ndarray,function_dir:Path,ntstep:int=10,downstream:bool=True) -> list[EventProperties]:
	"""
	Creates event tuple and used_invervals

	Inputs:
	gene : SKaTERGene object
	valid_nt : valid nucleotides (from checkNT)
	ntstep : step between used nucleotides (int, default=10)
	downstream : include downstream nucleotides (bool, default=True)

	Returns:
	eventParameters : EventProperties object
	"""
	eventParameters = []
	
	# Add function directory to path
	sys.path.append(str(function_dir.resolve()))

	# Check if gene has bonus coverage
	if gene.bonus == 0: downstream = False

	# Write Tuple
	for x in gene.events:
		#assert type(x) == SKaTERGene.Event

		# Load modules
		mod = import_module(x.code)
		
		# Get batic Functions
		basic_fun = (mod.calculateVI,mod.calculateDelta,mod.calculateDR) # [basic functions]	

		# Define basic properties
		lambdas = np.array(x.v) # [coords for lambdas]
		critNT = np.array([0] + [i[0] for i in x.critPoint]) # [critNTs] 
		critNT.sort()

		# Get nt to be analyzed
		if x.basic:
			#ntUsed = [np.arange(start=i,stop=j,step=ntstep)[valid_nt[np.arange(start=i,stop=j,step=ntstep)]] for i,j in zip(x.start,x.stop)]
			ntUsed = []
			for i,j in zip(x.start,x.stop):
				ntUsed.append(np.arange(start=i,stop=j)[valid_nt[i:j]][::ntstep])
			if downstream:
				int2nt = splitIntervals(np.concatenate(ntUsed[:-1]),x.critPoint)
				int2nt['terminal'] = deepcopy(ntUsed[-1])
			else:
				int2nt = splitIntervals(np.concatenate(ntUsed),x.critPoint)
				int2nt['terminal'] = []
			#ntUsed = np.concatenate(ntUsed)
		else:
			#ntUsed = np.arange(start=x.start,stop=x.stop,step=ntstep)[valid_nt[np.arange(start=x.start,stop=x.stop,step=ntstep)]]
			ntUsed = np.arange(start=x.start,stop=x.stop)[valid_nt[x.start:x.stop]][::ntstep]
			int2nt = splitIntervals(ntUsed,x.critPoint)
		
		nt = [] # [nt*interval]
		generator = [] # [generator*interval]
		for i in x.usedIntervals:
			nt.append(int2nt[i])
			generator.append(getattr(mod,'generator_'+i))
		if x.basic and len(int2nt['terminal'])>0:
			generator.append(getattr(mod,'generator_terminal'))
			nt.append(int2nt['terminal'])
		
		# Save Event
		eventParameters.append(EventProperties(lambdas,critNT,np.array(nt),basic_fun,generator))
	return eventParameters

def getCoverage(gene:Gene,beta:np.ndarray,gamma:np.ndarray,ntused:np.ndarray,timepoint_weight_algorithm:str = '',jct_weight_algorithm:str = ''):
	"""
	getCoverage creates a CovProperties tuple to hold coverage for gene

	Inputs:
	gene : SKaTERGene object
	beta : numpy array of beta
	gamma : numpy array of gamma
	ntused : numpy array of nucleotides used (from checkNT)
	timepoint_weight_algorithm : key for coverage weights
	jct_weight_algorithm : key for junction weights

	Returns:
	CovProperties object
	"""
	cov = np.transpose(np.transpose(gene.cov[:,ntused])*beta)
	jct = np.transpose(np.array([gene.jct[event.jct2coord[x]]*beta for event in gene.events for interval in event.usedIntervals for x in event.int2jct[interval]]))
	#temp = []
	#for event in gene.events:
	#	for interval in event.usedIntervals:
	#		for x in event.int2jct[interval]:
	#			temp.append(gene.jct[event.jct2coord[x]]*beta)
	#jct = np.transpose(np.array(temp))

	# Timepoint Weights
	if timepoint_weight_algorithm == 'no_zero':
		timepoint_weight = np.ones(len(gene.time))
		timepoint_weight[0] = 0
	elif timepoint_weight_algorithm == 'naive':
		total_counts = np.sum(cov,1)
		timepoint_weight = max(total_counts)/total_counts
		timepoint_weight[0] = 0
	elif timepoint_weight_algorithm == 'presubtract_contamination':
		alpha = 0.5
		c = 0.9
		temp = (gamma-alpha)/(max(gamma)-alpha)*c
		contaminate = cov[0]*temp[:,np.newaxis]
		total_counts = np.sum(cov-contaminate,1)
		timepoint_weight = max(total_counts)/total_counts
		timepoint_weight[0] = 0
	elif timepoint_weight_algorithm == 'approaching_steady_state':
		# Intermediate state weights
		norm_cov = cov / np.sum(cov,1)[:,np.newaxis]
		rank = np.array([0]+[sum((norm_cov[i]-norm_cov[-1])**2) for i in range(1,len(norm_cov))])
		timepoint_weight = 7*rank/sum(rank)
		timepoint_weight[0] = 0
		timepoint_weight[-1] = 1
	elif timepoint_weight_algorithm == 'no_steady':
		timepoint_weight = np.ones(len(gene.time))
		timepoint_weight[-1] = 0
	else:
		timepoint_weight = np.ones(len(gene.time))

	if jct_weight_algorithm == '':
		jct_weight = 10*np.ones(len(jct[0]))
	elif jct_weight_algorithm == '1K_CPS':
		jct_weight = []
		for event in gene.events:
			for interval in event.usedIntervals:
				for x in event.int2jct[interval]: 
					if event.jct2coord[x][-1] == 'C':
						jct_weight.append(1000)
					else:
						jct_weight.append(1)
	elif jct_weight_algorithm == 'Distance':
		jct_weight = []
		for event in gene.events:
			for interval in event.usedIntervals:
				for x in event.int2jct[interval]: 
					if event.jct2coord[x][-1] == 'C':
						jct_weight.append(event.jct2coord[x][0])
					elif event.jct2coord[x][-1] == 'J':
						jct_weight.append(event.jct2coord[x][1]-event.jct2coord[x][0])
					else:
						jct_weight.append(1)
	elif jct_weight_algorithm == 'None': # No weights
		jct_weight = np.zeros(len(jct[0]))
	elif jct_weight_algorithm == 'jct':
		jct_weight = []
		for event in gene.events:
			for interval in event.usedIntervals:
				for x in event.int2jct[interval]: 
					if event.jct2coord[x][-1] == 'J':
						jct_weight.append(10)
					else:
						jct_weight.append(0)
	else:
		jct_weight = np.zeros(len(jct[0]))

	return CovProperties(gene.time,cov,jct,timepoint_weight,np.array(jct_weight),gamma)