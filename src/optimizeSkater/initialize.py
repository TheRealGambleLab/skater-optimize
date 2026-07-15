import sys
import pickle
import logging
import numpy as np

from pathlib import Path
from typing import Callable
from importlib import import_module

from formats import SkaterData, OptimizerSolution, Bounds
from formats.events import overlap, get_event_code

from .evolve import getBounds
from .core import Intervals, Junctions, Event, RssProperties

def get_constitutive_introns(grouped_introns:dict[tuple[int,int],list[tuple[int,int,int]]]) -> set[tuple[int,int]]:
	return {(start,stop) for (start,stop),introns in grouped_introns.items() if len(introns) == 1 and (introns[0][0],introns[0][1]) == (start,stop)}

def getEmpirics(gene:SkaterData,timepoints:np.ndarray,introns:list[tuple[int,int]],offset:float) -> np.ndarray:
	# Allocate array for empirics
	empirics = np.full(4+len(introns)+len(gene.cps)+len(timepoints),np.nan,dtype=float)

	# Splicing: total number of junctional reads.
	splice_start = 4
	for idx,i in enumerate(introns):
		empirics[splice_start+idx] = sum(float(len(pos)) for pos,_ in gene.introns[i])

	# Cleavage: distance past CPS.
	cleave_start = splice_start + len(introns)
	for idx,c in enumerate(gene.cps):
		empirics[cleave_start+idx] = len(gene.cov[0]) - c

	# Find coordinates of constitutive exonic and nascent
	constitutive_exonic = np.ones(len(gene.cov[0]),dtype=bool)
	constitutive_nascent = np.zeros(len(gene.cov[0]),dtype=bool)

	# Trim by cps
	constitutive_exonic[min(gene.cps):] = False

	# Trim by introns
	for start,stop in introns:
		constitutive_exonic[start:stop] = False

	# Constitutive nascent positions are segments that are always intronic.
	crit = sorted(set([0,len(gene.cov[0])] + list(gene.cps) + [x for i in introns for x in i]))
	for start,stop in zip(crit[:-1],crit[1:]):
		open_here = [i for i in introns if i[0] == start]
		close_next = [i for i in introns if i[1] == stop]
		if any(i in close_next for i in open_here):
			constitutive_nascent[start:stop] = True
	constitutive_nascent[max(gene.cps):] = True

	# Elongation: total constitutive intronic coverage in the matching timepoint.
	elongation_start = cleave_start + len(gene.cps)
	for idx in range(len(timepoints)-2):
		empirics[elongation_start+idx] = float(np.sum(gene.cov[idx+1,constitutive_nascent]))/np.sum(constitutive_nascent)

	empirics[3] = float(np.sum(gene.cov[0,constitutive_nascent]))/np.sum(constitutive_nascent)
	empirics[2] = float(np.sum(gene.cov[-1,constitutive_nascent]))/np.sum(constitutive_nascent)

	# Contamination: total constitutive exonic coverage in 0 timepoint.
	empirics[-2] = offset
	empirics[-1] = float(np.sum(gene.cov[0,constitutive_exonic]))/np.sum(constitutive_exonic)

	return empirics

def get_groups(introns:list[tuple[int,int]],cps:list[int]) -> tuple[dict[tuple[int,int],list[tuple[int,int,int]]],list[tuple[int,int,int]],list[tuple[int,int]]]:
	# Sort introns
	introns.sort(key=lambda x: (x[1],x[0]))
	introns_idx = [(i[0],i[1],j) for j,i in enumerate(introns)]

	# Sort CPS
	cps.sort()
	cleave = [(c,i+len(introns)) for i,c in enumerate(cps)]

	# Group introns by interval
	grouped_introns = overlap(introns_idx)

	# Find introns in base event (i.e. those that conflict with cps)
	basic = []
	remove_intervals = []
	for i,k in grouped_introns.items():
		if any([i[0] <= c[0] <= i[1] for c in cleave]):
			basic.extend(k)
			remove_intervals.append(i)
	for i in remove_intervals: del grouped_introns[i]

	return grouped_introns,basic,cleave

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

def initialize_intervals(start:np.ndarray,stop:np.ndarray,subgroup:list[tuple[int,int,int]],basic:list[tuple[int,int,int]],cleave:list[tuple[int,int]]) -> tuple[Intervals,tuple[Callable[[np.ndarray], bool],np.ndarray]]:
	local_introns = subgroup + basic	

	# Get local v index
	local_v = np.sort([-1] + [i[2] for i in local_introns] + [i[1] for i in cleave]) + 4

	# Get local crticical point index
	local_c = np.unique([0] + [i[0] for i in local_introns] + [i[1] for i in local_introns] + [i[0] for i in cleave])
	
	# Get event code
	event_code = get_event_code(local_introns,cleave)

	# Load functions
	mod = import_module(event_code)
	f_z:Callable[[np.ndarray],bool] = mod.zeroCheck
	f_vi: Callable[[np.ndarray],np.ndarray] = mod.calculateVI
	f_dr: Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] = mod.calculateDR
	f_delta: Callable[[np.ndarray],np.ndarray] = mod.calculateDelta
	f_cov: Callable[[np.ndarray,np.ndarray,np.ndarray,float,float,float,np.ndarray,np.ndarray,np.ndarray,np.ndarray,float,float],np.ndarray] = mod.coverage

	# Define weight algorithm for timepoint
	weight = 1.0

	return Intervals(start,stop,weight,event_code,local_v,local_c,f_vi,f_dr,f_delta,f_cov), (f_z, local_v)

def initialize_junctions(intron:tuple[int,int],position:np.ndarray,status:np.ndarray,timepoint:float,grouped_introns:dict[tuple[int,int],list[tuple[int,int,int]]],basic:list[tuple[int,int,int]],cleave:list[tuple[int,int]],spliceout_distance:int,max_nt:int) -> tuple[list[Junctions],list[tuple[Callable[[np.ndarray], bool],np.ndarray]]]:
	logger = logging.getLogger()
	# Sort groups by position
	groups =  [i for i in grouped_introns.keys()]
	groups.sort()
	next_window = [groups[i+1][0] for i in range(len(groups[:-1]))]+[float('inf')]

	# Sort positions and status
	sort_idx = np.argsort(position)
	pos_sorted = position[sort_idx]
	status_sorted = status[sort_idx]

	# Trim junction positions by tau
	in_bounds = np.logical_and(pos_sorted >= 0, pos_sorted < max_nt)
	if not np.all(in_bounds):
		logger.debug(f'Filtered {np.sum(~in_bounds)} out-of-bounds junction positions for {intron} at time {timepoint}')
	pos_sorted = pos_sorted[in_bounds]
	status_sorted = status_sorted[in_bounds]

	# Screen positions past CPS in first timepoint
	if timepoint == 0:
		sort_idx = pos_sorted < max([x[0] for x in cleave])
		pos_sorted = pos_sorted[sort_idx]
		status_sorted = status_sorted[sort_idx]

	local_introns = [i for i in basic] # Add basic introns
	unassigned_positions = np.ones(len(pos_sorted),dtype=bool)
	junction_list = []
	zerocheck_list = []

	# Check if intron is basic (i.e. its first interval MAY NOT BE IN A GROUP).
	if intron in [(i[0],i[1]) for i in basic]:
		# Next group start position
		upcoming_window = min([g[0] for g in groups if g[0] > intron[1]], default=float('inf'))

		# Remove duplicates
		local_introns = list(set(basic))
		
		# Sort by intron number
		local_introns.sort(key = lambda x : x[2])

		# Determine which positions need this group (i.e. all positions until the next group starts that are not yet assigned).
		idx = np.where(np.logical_and(pos_sorted < upcoming_window, unassigned_positions))[0]

		# If no positions, skip
		if len(idx) > 0:
			# Find event code
			event_code = get_event_code(local_introns,cleave)

			# Determine which junction should be used
			for j,x in enumerate(local_introns):
				if intron == (x[0],x[1]):
					jct_str = 'J' + event_code.split('J')[1:][j]
					break

			# Load event module
			try: mod = import_module(event_code)
			except ModuleNotFoundError: 
				logger.debug(f'Missing module {event_code}')
				return junction_list, zerocheck_list

			# Get functions from module
			try:
				f_z:Callable[[np.ndarray],bool] = mod.zeroCheck
				f_vi:Callable[[np.ndarray],np.ndarray] = mod.calculateVI
				f_dr:Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] = mod.calculateDR
				f_delta: Callable[[np.ndarray],np.ndarray] = mod.calculateDelta
				f_jct: Callable[[np.ndarray,np.ndarray,np.ndarray,float,float,float,np.ndarray,np.ndarray,np.ndarray,np.ndarray,float,float,int],np.ndarray] = getattr(mod,jct_str)
			except AttributeError:
				logger.debug(f'Incomplete module {event_code}')
				return junction_list, zerocheck_list

			# Get local v index
			local_v = np.sort([-1] + [j[2] for j in local_introns] + [j[1] for j in cleave]) + 4

			# Get local crticical point index
			local_c = np.unique([0] + [j[0] for j in local_introns] + [j[1] for j in local_introns] + [j[0] for j in cleave])
			
			# Get local weight
			weight = 1.0

			# Add junction to junction list
			jct = Junctions(intron[0],intron[1],pos_sorted[idx],status_sorted[idx],timepoint,weight,event_code,spliceout_distance,local_v,local_c,f_vi,f_dr,f_delta,f_jct)
			junction_list.append(jct)

			# Get new zerochecker
			zerocheck_list.append((f_z,local_v))

			# Update unassiged_positions
			unassigned_positions[idx] = False

	for i in range(len(groups)):
		if intron[0] > groups[i][1]: continue # intron starts after group

		# Add intervening introns to list of local introns
		local_introns.extend(grouped_introns[groups[i]])

		# Remove duplicates
		local_introns = list(set(local_introns))
		
		# Sort by intron number
		local_introns.sort(key = lambda x : x[2])

		# Determine which positions need this group (i.e. all positions until the next group starts that are not yet assigned).
		idx = np.where(np.logical_and(pos_sorted < next_window[i], unassigned_positions))[0]

		# If no positions, skip
		if len(idx) == 0: continue

		# Find event code
		event_code = get_event_code(local_introns,cleave)

		# Determine which junction should be used
		for j,x in enumerate(local_introns):
			if intron == (x[0],x[1]):
				jct_str = 'J' + event_code.split('J')[1:][j]
				break

		# Load event module
		try: mod = import_module(event_code)
		except ModuleNotFoundError: 
			logger.debug(f'Missing module {event_code}')
			break

		# Get functions from module
		try:
			f_z:Callable[[np.ndarray],bool] = mod.zeroCheck
			f_vi:Callable[[np.ndarray],np.ndarray] = mod.calculateVI
			f_dr:Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] = mod.calculateDR
			f_delta: Callable[[np.ndarray],np.ndarray] = mod.calculateDelta
			f_jct: Callable[[np.ndarray,np.ndarray,np.ndarray,float,float,float,np.ndarray,np.ndarray,np.ndarray,np.ndarray,float,float,int],np.ndarray] = getattr(mod,jct_str)
		except AttributeError:
			logger.debug(f'Incomplete module {event_code}')
			break

		# Get local v index
		local_v = np.sort([-1] + [i[2] for i in local_introns] + [i[1] for i in cleave]) + 4

		# Get local crticical point index
		local_c = np.unique([0] + [j[0] for j in local_introns] + [j[1] for j in local_introns] + [j[0] for j in cleave])

		# Get local weight
		weight = 1.0

		# Add junction to junction list
		jct = Junctions(intron[0],intron[1],pos_sorted[idx],status_sorted[idx],timepoint,weight,event_code,spliceout_distance,local_v,local_c,f_vi,f_dr,f_delta,f_jct)
		junction_list.append(jct)

		# Get new zerochecker
		zerocheck_list.append((f_z,local_v))

		# Update unassiged_positions
		unassigned_positions[idx] = False

	return junction_list, zerocheck_list

def initialize_events(intervals:list[Intervals],junctions:list[Junctions]) -> list[Event]:
	# Initialize a dictionary of Events keyed by tuple[event_code,v,critpoints,f_vi,f_dr,f_delta]
	grouped_events:dict[tuple,Event] = {}

	for x in intervals:
		k = (x.event_code, tuple(x.v.tolist()), tuple(x.crit.tolist()))
		if k not in grouped_events.keys():
			grouped_events[k] = Event([],[],x.event_code,x.v,x.crit,x.f_vi,x.f_dr,x.f_delta)
		grouped_events[k].cov.append(x)

	for x in junctions:
		k = (x.event_code, tuple(x.v.tolist()), tuple(x.crit.tolist()))
		if k not in grouped_events.keys():
			grouped_events[k] = Event([],[],x.event_code,x.v,x.crit,x.f_vi,x.f_dr,x.f_delta)
		grouped_events[k].jct.append(x)

	return list(grouped_events.values())

def initialize_zerocheck(check_functions:list[tuple[Callable[[np.ndarray],bool],np.ndarray]]) -> Callable[[np.ndarray],bool]:
	# Return zeroCheck closure
	def zeroCheck(var:np.ndarray) -> bool:
		for f_zero, idx in check_functions:
			if not f_zero(var[idx]):
				return False
		return True
	return zeroCheck

def initialize_gene(gene:SkaterData,config:dict) -> tuple[Callable[[np.ndarray], bool],list[Event], float]:
	# Add functions to PATH
	function_dir = Path(config['files']['function_directory'])
	sys.path.append(str(function_dir.resolve()))

	# Get intron and CPS indexes and groups
	grouped_introns, basic, cleave = get_groups([i for i in gene.introns.keys()],[i for i in gene.cps])

	# Get list of positions
	positions = [0, len(gene.cov[0])]
	for i in grouped_introns.keys(): positions.extend([i[0],i[1]])
	positions = np.unique(positions)

	# Allocate arrays for zeroCheckers, intervals, and junctions
	intervals:list[Intervals] = []
	junctions:list[Junctions] = []
	zero_checkers:list[tuple[Callable[[np.ndarray],bool], np.ndarray]] = []

	# Initialize Intervals
	basic_starts = []
	basic_stops = []
	for start,stop in zip(positions[:-1],positions[1:]):
		# Check if positions are in the interval
		if (start,stop) not in grouped_introns.keys():
			basic_starts.append(start)
			basic_stops.append(stop)
			continue
		i,z = initialize_intervals(np.array([start]),np.array([stop]),grouped_introns[(start,stop)],basic,cleave)
		intervals.append(i)
		zero_checkers.append(z)
	i,z = initialize_intervals(np.array(basic_starts),np.array(basic_stops),[],basic,cleave)
	intervals.append(i)
	zero_checkers.append(z)

	# Initialize Junctions
	for i,x in gene.introns.items():
		for j,t in enumerate(np.array(config['experimental']['times'])):
			pos = x[j][0]
			status = x[j][1]
			jct,z = initialize_junctions(i,pos,status,t,grouped_introns,basic,cleave,config['parser']['spliceout_distance'],len(gene.cov[0]))
			junctions.extend(jct)
			zero_checkers.extend(z)

	# Group Junctions and intervals
	event_list = initialize_events(intervals,junctions)

	# Define zero_checker functions
	zero_checker = initialize_zerocheck(zero_checkers)

	# Calculate constitutively excluded coverage
	excluded_pos = np.zeros(len(gene.cov[0]),dtype=bool)
	for i in get_constitutive_introns(grouped_introns): excluded_pos[i[0]:i[1]] = True
	excluded_pos[max(gene.cps):] = True
	if np.any(excluded_pos): nascent = np.sum(gene.cov[0][excluded_pos]) / np.sum(excluded_pos)
	else: nascent = 0

	return zero_checker,event_list, nascent

def initialize(config:dict,gene_path:Path,bound:Bounds=Bounds()) -> tuple[OptimizerSolution,np.ndarray,Callable[[np.ndarray],bool],RssProperties]:
	logger = logging.getLogger('__main__')

	with open(gene_path,'rb') as fb:
		gene:SkaterData = pickle.load(fb)
	logger.debug('loaded gene')

	# Read experimental properties
	gamma = np.array(config['experimental']['gamma'])
	beta = np.array(config['experimental']['beta'])
	alpha = float(config['experimental']['alpha'])
	time = np.array(config['experimental']['times'])
	nt_step = int(config['initialize']['nt_step'])
	min_background = float(config['initialize']['min_background'])
	max_background = float(config['initialize']['max_background'])
	background_ratio = float(config['initialize']['background_fraction'])
	junction_error = float(config['initialize']['junction_error'])

	# Get parameter bounds
	bounds = getBounds(bound,len(gene.introns),len(gene.cps),len(time))
	logger.debug('loaded bounds')

	# Get initialization properties
	unreleased_bool = config['initialize']['unreleased']
	likelihood_bool = config['initialize']['likelihood']
	timepoint_weights = np.ones(len(time))

	# Initialize mask properties
	mask = np.ones(len(gene.cov[0]),dtype=bool)
	tss_mask = int(config['initialize']['mask'])
	mask[:tss_mask] = False

	# Initialize main properties
	zeroCheck, event_list, nascent = initialize_gene(gene,config)
	offset = min(max_background,max(background_ratio*nascent,min_background))*beta[0]

	# Gather RssProperties
	rss_prop = RssProperties(time,gamma,beta,timepoint_weights,gene.cov,mask,event_list,unreleased_bool,likelihood_bool,alpha,nt_step,offset,junction_error)

	# Get save parameters
	temp_introns = [x for x in gene.introns.keys()]
	temp_introns.sort(key=lambda x: (x[1], x[0]))
	if gene.strand == '+':
		tss = gene.tss
		tes = [x + gene.tss for x in gene.cps]
		tes.sort()
		introns = [(x[0]+gene.tss,x[1]+gene.tss) for x in temp_introns]
	else:
		tss = gene.tss
		tes = [gene.tss - x for x in gene.cps]
		tes.sort(reverse=True)
		introns = [(gene.tss-x[1],gene.tss-x[0]) for x in temp_introns]
	downstream = len(gene.cov[0]) - max(gene.cps)
	empirics = getEmpirics(gene,time,temp_introns,offset)
	gene_prop = OptimizerSolution(gene.gene,gene.chrom,gene.strand,tss,tes,downstream,introns,-1,0,np.nan,'',np.array([]),empirics)
	return gene_prop,bounds,zeroCheck,rss_prop
