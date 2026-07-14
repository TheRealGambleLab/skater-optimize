import math
import numpy as np

from numba import njit
from typing import Callable
from dataclasses import dataclass, field

@dataclass
class Intervals:
	start:np.ndarray # array of start idx
	stop:np.ndarray # array of stop idx
	weight:float # weight for this interval
	event_code:str # identity of this event
	v:np.ndarray # array of idx of parameters needed for optimization
	crit:np.ndarray # array of critpoints
	f_vi: Callable[[np.ndarray],np.ndarray] # (param[v]) -> vi
	f_dr: Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] # (param[v],vi,tau[crit]) -> dr
	f_delta: Callable[[np.ndarray],np.ndarray] # (tau[crit]) -> d
	f_cov: Callable[[np.ndarray,np.ndarray,np.ndarray,float,float,float,np.ndarray,np.ndarray,np.ndarray,np.ndarray,float,float],np.ndarray] #(nt,tau,crit,param[0],param[1],param[2],param[v],d,vi,dr,mature,time) -> cov

@dataclass
class Junctions:
	start:int # intron start nt
	stop:int # intron stop nt
	pos:np.ndarray # array of positions (int)
	status:np.ndarray # array of splice status (bool)
	timepoint:float # timepoint for sample
	weight:float # weight for this junction
	event_code:str # identity of this event
	spliceout_distance:int # distance from 3' splice site to require intervening introns spliced out
	v:np.ndarray # array of idx of parameters needed for optimization
	crit:np.ndarray # array of critpoints
	f_vi: Callable[[np.ndarray],np.ndarray] # (param[v]) -> vi
	f_dr: Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] # (param[v],vi,tau[crit]) -> dr
	f_delta: Callable[[np.ndarray],np.ndarray] # (tau[crit]) -> d
	f_jct: Callable[[np.ndarray,np.ndarray,np.ndarray,float,float,float,np.ndarray,np.ndarray,np.ndarray,np.ndarray,float,float,int],np.ndarray] #(nt,tau,crit,param[0],param[1],param[2],param[v],d,vi,dr,mature,time,spliceout_distance) -> jct

@dataclass
class Event:
	cov: list[Intervals]
	jct: list[Junctions]
	event_code:str # identity of this event
	v:np.ndarray # array of idx of parameters needed for optimization
	crit:np.ndarray # array of critpoints
	f_vi: Callable[[np.ndarray],np.ndarray] # (param[v]) -> vi
	f_dr: Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] # (param[v],vi,tau[crit]) -> dr
	f_delta: Callable[[np.ndarray],np.ndarray] # (tau[crit]) -> d

@njit(cache=True)
def _calculate_fixed(cov:np.ndarray,pos:np.ndarray) -> float:
	fixed_component = 0
	for c in cov[pos]: 
		fixed_component += math.lgamma(c+1)
	return fixed_component

def _fixed_likelihood_component(props:'RssProperties') -> float:
	if not props.likelihood: return 0.0
	fixed = 0.0
	for x in props.events:
		for y in x.cov:
			# Get nucleotides used in optimizer
			nts = np.concatenate([np.arange(i,j) for i,j in zip(y.start,y.stop)])

			# Mask skipped nucleotides
			nts = nts[props.mask[nts]]

			for i in range(len(props.timepoints)):
				fixed += _calculate_fixed(props.cov[i],nts)*props.weights[i]*y.weight
	return fixed

@dataclass
class RssProperties:
	timepoints:np.ndarray # array of timepoints (floats)
	gamma:np.ndarray # array of gamma for each timpoint (floats)
	beta:np.ndarray
	weights:np.ndarray # array of weights for each timepoint (floats)
	cov:np.ndarray # array (2d) of coverage information (not split up to event and intervals)
	mask:np.ndarray # array(1d) of nucleotides skipped during calculations
	events: list[Event]
	unreleased: bool # include unreleased polymerases in mature mRNA fraction
	likelihood: bool # Use likelihood instead of RSS
	alpha:float=0.31 # Drosophila exon/intron ratio
	nt_step:int=1 # nucleotide bin size for tau calculations
	coverage_background:float=1e-12 # numerical floor for the coverage likelihood
	junction_error:float=0.01 # probability of observing the incorrect splice status
	fixed:float = field(init=False) # Fixed component of likelihood

	def __post_init__(self) -> None:
		self.fixed = _fixed_likelihood_component(self) if self.likelihood else 0.0

@njit(cache = True)
def getTau(polRate:np.ndarray,times:np.ndarray,nts:np.ndarray,nt_step:int=1) -> np.ndarray:
	output = np.zeros(len(nts),float)
	polRate_local = np.append(polRate,polRate[-1])
	speedZone = 0
	passed = 0
	elapsed = 0
	for i in range(len(nts)):
		flag = True
		while flag:
			if nts[i] < passed + polRate_local[speedZone]*(times[speedZone+1]-times[speedZone]):
				output[i] = elapsed + (nts[i]-passed)/polRate_local[speedZone]
				flag = False
			else:
				elapsed += times[speedZone+1]-times[speedZone]
				passed += polRate_local[speedZone]*(times[speedZone+1]-times[speedZone])
				speedZone += 1
	if nt_step > 1:
		bin_start = 0
		while bin_start < len(nts):
			bin_stop = min(bin_start+nt_step,len(nts))
			output[bin_start:bin_stop] = np.average(output[bin_start:bin_stop])
			bin_start = bin_stop
	return output

def calc_score(parameters:np.ndarray,props:RssProperties) -> float:
	# Calculate contamination
	if props.unreleased: 
		# NOTE SHOULD THIS BE USING TOTAL CLEAVAGE RATE INSTEAD OF ONLY THE FINAL ONE?
		mature = (props.gamma-props.alpha)/(max(props.gamma)-props.alpha)*parameters[-1] + parameters[-2]*np.exp(-parameters[-1*len(props.timepoints)-1]*props.timepoints)
	else:
		mature = (props.gamma-props.alpha)/(max(props.gamma)-props.alpha)*parameters[-1]

	# Calculate time2nucleotide
	tau = getTau(parameters[-len(props.timepoints):-2], props.timepoints, np.arange(len(props.cov[0])), props.nt_step)

	# Calcluate scores
	score = 0.0
	score += props.fixed
	for x in props.events:
		# Calculate fixed properties
		vi = x.f_vi(parameters[x.v])
		dr = x.f_dr(parameters[x.v],vi,tau[x.crit])
		delta = x.f_delta(tau[x.crit])

		# Iterate through each interval
		for y in x.cov:
			# Get nucleotides to interrogate
			nts = np.concatenate([np.arange(i,j) for i,j in zip(y.start,y.stop)])

			# Mask skipped nucleotides
			nts = nts[props.mask[nts]]

			# Calculate coverage for each timepoint
			for i,t in enumerate(props.timepoints):
				p = y.f_cov(nts,tau,y.crit,parameters[0],parameters[1],parameters[2],parameters[y.v],delta,vi,dr,mature[i],t)
				if props.likelihood:
					p = np.maximum(p,0) + props.coverage_background
				p = p / props.beta[i]
				if props.likelihood:
					score -= np.sum(props.cov[i,nts]* np.log(p) - p)*props.weights[i]*y.weight
				else:
					score += np.sum((p-props.cov[i,nts])**2)*props.weights[i]*y.weight 

		# Iterate through each junction
		for y in x.jct:
			timepoint_idx = np.searchsorted(props.timepoints, y.timepoint) 
			p = y.f_jct(y.pos,tau,y.crit,parameters[0],parameters[1],parameters[2],parameters[y.v],delta,vi,dr,mature[timepoint_idx],y.timepoint,y.spliceout_distance)
			if props.likelihood:
				# Allow a small observation/classification error so a mechanistic
				# probability of zero or one does not make one read dominate the fit.
				p = np.clip(p,0.0,1.0)
				p_observed = props.junction_error + (1.0-2.0*props.junction_error)*p
				score -= np.sum(y.status*np.log(p_observed) + (1-y.status)*np.log1p(-p_observed))*y.weight
			else:
				score += np.sum((p - y.status)**2)*y.weight
	return score

def model_cov(parameters:np.ndarray,props:RssProperties) ->np.ndarray:
	# Calculate contamination
	if props.unreleased: 
		# NOTE SHOULD THIS BE USING TOTAL CLEAVAGE RATE INSTEAD OF ONLY THE FINAL ONE?
		mature = (props.gamma-props.alpha)/(max(props.gamma)-props.alpha)*parameters[-1] + parameters[-2]*np.exp(-parameters[-1*len(props.timepoints)-1]*props.timepoints)
	else:
		mature = (props.gamma-props.alpha)/(max(props.gamma)-props.alpha)*parameters[-1]

	# Calculate time2nucleotide
	tau = getTau(parameters[-len(props.timepoints):-2], props.timepoints, np.arange(len(props.cov[0])), props.nt_step)

	# Allocate coverage and junctional arrays
	cov = np.ones((len(props.timepoints),len(props.cov[0])))*np.nan

	for x in props.events:
		# Calculate fixed properties
		vi = x.f_vi(parameters[x.v])
		dr = x.f_dr(parameters[x.v],vi,tau[x.crit])
		delta = x.f_delta(tau[x.crit])

		# Iterate through each interval
		for y in x.cov:
			# Get nucleotides to interrogate
			nts = np.concatenate([np.arange(i,j) for i,j in zip(y.start,y.stop)])

			# Calculate coverage for each timepoint
			for i,t in enumerate(props.timepoints):
				p = y.f_cov(nts,tau,y.crit,parameters[0],parameters[1],parameters[2],parameters[y.v],delta,vi,dr,mature[i],t) 
				if props.likelihood: p = np.maximum(p,0) + props.coverage_background
				cov[i][nts] = p / props.beta[i]

	return cov

def model_jct(parameters:np.ndarray,props:RssProperties) -> dict[tuple[int,int],tuple[np.ndarray,list[np.ndarray]]]:
	# Calculate contamination
	if props.unreleased: 
		# NOTE SHOULD THIS BE USING TOTAL CLEAVAGE RATE INSTEAD OF ONLY THE FINAL ONE?
		mature = (props.gamma-props.alpha)/(max(props.gamma)-props.alpha)*parameters[-1] + parameters[-2]*np.exp(-parameters[-1*len(props.timepoints)-1]*props.timepoints)
	else:
		mature = (props.gamma-props.alpha)/(max(props.gamma)-props.alpha)*parameters[-1]

	# Calculate time2nucleotide
	tau = getTau(parameters[-len(props.timepoints):-2], props.timepoints, np.arange(len(props.cov[0])), props.nt_step)
	
	# Determine final position of junctional arrays
	jct_max_pos:dict[tuple[int,int],int] = {}
	for x in props.events:
		for y in x.jct:
			intron = (y.start,y.stop)
			if intron not in jct_max_pos.keys():
				jct_max_pos[intron] = max(y.pos)
			else:
				jct_max_pos[intron] = max(jct_max_pos[intron],max(y.pos))

	# Allocate junction arrays
	jct:dict[tuple[int,int],tuple[np.ndarray,list[np.ndarray]]] = {}
	for i,j in jct_max_pos.items():
		pos = np.arange(i[1],j+1)
		jct[i] = (pos,[pos*np.nan for _ in range(len(props.timepoints))])


	for x in props.events:
		# Calculate fixed properties
		vi = x.f_vi(parameters[x.v])
		dr = x.f_dr(parameters[x.v],vi,tau[x.crit])
		delta = x.f_delta(tau[x.crit])

		# Iterate through each junction
		for y in x.jct:
			# Find index of current timepoint
			timepoint_idx = np.searchsorted(props.timepoints, y.timepoint) 

			local_pos = jct[(y.start,y.stop)][0]
			p = y.f_jct(local_pos,tau,y.crit,parameters[0],parameters[1],parameters[2],parameters[y.v],delta,vi,dr,mature[timepoint_idx],y.timepoint,y.spliceout_distance)
			jct[(y.start,y.stop)][1][timepoint_idx][:] = p

	return jct
