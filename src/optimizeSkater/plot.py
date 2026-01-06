import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from pathlib import Path
from itertools import cycle
from collections import namedtuple

from formats import Gene

from .gene import Model
from .optimize import ParameterEvolution

matplotlib.use('Agg')  # Set the rendering backend to 'Agg'

def get_weight_intervals(introns,txend):
	ExonWeight = namedtuple('IntervalType','start stop type')
	# Get list of all intervals:
	point_coord = [0] # Coordinate
	point_opens = [ [] ] # Alternatively included intervals starts
	point_closes = [ [] ] # Alternatively inclued interval ends
	
	for x in introns:
		# First handle 5' end of the intron
		if x[0] in point_coord:
			point_opens[point_coord.index(x[0])].append(x[2])
		else:
			point_coord.append(x[0])
			point_opens.append([x[2]])
			point_closes.append([])
		# Then handle 3' end
		if x[1] in point_coord:
			point_closes[point_coord.index(x[1])].append(x[2])
		else:
			point_coord.append(x[1])
			point_opens.append([])
			point_closes.append([x[2]])
	for i in range(len(txend)):
		point_coord.append(txend[i])
		point_opens.append([len(introns)+i])
		point_closes.append([])
		
	# Sort
	idx = np.argsort(point_coord)
	point_coord = [point_coord[i] for i in idx]
	point_opens = [point_opens[i] for i in idx]
	point_closes = [point_closes[i] for i in idx]

	# Find intervals:
	intervals_intronic = []
	intervals_alternative = []
	intervals_exonic = []
	open_intervals = []
	for i in range(len(point_coord)-1):
		# Update intervals:
		for k in point_opens[i]: open_intervals.append(k)
		for k in point_closes[i]: open_intervals.remove(k)

		# Check if interval is intronic:
		if any(x in point_opens[i] for x in point_closes[i+1]):
			intervals_intronic.append(ExonWeight(point_coord[i],point_coord[i+1],'I'))
		elif len(open_intervals) > 0:
			intervals_alternative.append(ExonWeight(point_coord[i],point_coord[i+1],'A'))
		else:
			intervals_exonic.append(ExonWeight(point_coord[i],point_coord[i+1],'C'))
	
	# Reorder to make plots nicer:
	output = intervals_intronic+intervals_alternative+intervals_exonic
	return output

def plotCoverage(gene:Gene,models:dict[str,Model]={},saveFig='',usedNT = [],model=False,splitTime=False,timepoints=[],genome_track=False,show_splicing=False):
	#assert type(gene) == Gene
	if len(timepoints) == 0: timepoints = np.arange(len(gene.time))
	# Get coverage information from events
	nt = np.arange(max(gene.txend)+gene.bonus)
	
	exon_weight_intervals = get_weight_intervals(gene.introns,gene.txend)
	
	if not splitTime:
		plt.figure()
		for i in timepoints:
			plt.plot(nt,gene.cov[i],label=gene.time[i])
			if model:
				for j,m in models.items():
					plt.plot(nt,m.cov[i],label = j+' '+str(gene.time[i]))
			
			if genome_track:
				# Find exonic sequences
				for x in exon_weight_intervals:
					if x.type == 'I':
						plt.plot(np.arange(start=x.start,stop=x.stop),-1*np.ones(x.stop-x.start),linewidth=1,color='black')
					elif x.type == 'A':
						plt.plot(np.arange(start=x.start,stop=x.stop),-1*np.ones(x.stop-x.start),linewidth=2,color='grey')
					elif x.type == 'C':
						plt.plot(np.arange(start=x.start,stop=x.stop),-1*np.ones(x.stop-x.start),linewidth=4,color='silver')
				# Find cleavage sites
				for x in gene.txend:
					plt.plot([x],[-1],'r|')
		plt.legend()
		plt.xlabel('Position from TSS (nt)')
		plt.ylabel('Coverage')
		if len(saveFig) > 0:
			plt.savefig(saveFig)
			plt.close()
		else:
			plt.show()
	else:
		for i in timepoints:
			plt.figure()
			plt.plot(nt,gene.cov[i],label='data')
			if model:
				for j,m in models.items():
					plt.plot(nt,m.cov[i],label=j)
			if len(usedNT) > 0:
				plt.plot(nt[usedNT],gene.cov[i][usedNT],'.',label='used')

			if genome_track:
				# Find exonic sequences
				for x in exon_weight_intervals:
					if x.type == 'I':
						plt.plot(np.arange(start=x.start,stop=x.stop),-1*np.ones(x.stop-x.start),linewidth=1,color='black')
					elif x.type == 'A':
						plt.plot(np.arange(start=x.start,stop=x.stop),-1*np.ones(x.stop-x.start),linewidth=2,color='grey')
					elif x.type == 'C':
						plt.plot(np.arange(start=x.start,stop=x.stop),-1*np.ones(x.stop-x.start),linewidth=4,color='silver')
				# Find cleavage sites
				for x in gene.txend:
					plt.plot([x],[-1],'r|')
			if show_splicing:
				for j in range(len(gene.introns)):
					plt.plot(np.arange(start=gene.introns[j][0],stop=gene.introns[j][1]),(-2*j-4)*np.ones(gene.introns[j][1]-gene.introns[j][0]),color='darkgoldenrod')
				
			plt.legend()
			plt.xlabel('Position from TSS (nt)')
			plt.ylabel('Coverage')
			plt.title(gene.time[i])
			if len(saveFig) > 0:
				plt.savefig(saveFig+str(gene.time[i])+'.png',dpi=400)
				plt.close()
			else:
				plt.show()
"""
def plotZeroContaminationCoverage(gene,gamma,beta,alpha,c,saveFig='',model=False,timepoints=[]):
	#assert type(gene) == Gene
	if len(timepoints) == 0: timepoints = np.arange(start=0,stop=len(gene.time))
	# Get coverage information from events
	nt = np.arange(max(gene.txend)+gene.bonus)
	
	# Get Contamination:
	timepoint_zero = gene.cov[0]*beta[0] # Get raw coverage
	contaminate = (gamma-alpha)/(max(gamma)-alpha)*c
	print('gamma',gamma)
	print('alpha',alpha)
	print('c',c)
	print('contaminate multiplier:',contaminate)

	exon_weight_intervals = get_weight_intervals(gene.introns,gene.txend)
	for i in timepoints:
		local_contamination = timepoint_zero*contaminate[i]/beta[i]
		local_coverage = gene.cov[i] - local_contamination

		plt.figure()
		plt.plot(nt,local_coverage,label='data')
		if model:
			for j in range(len(gene.model_name)):
				plt.plot(nt,gene.modelCov[j][i],label=gene.model_name[j])

		# ANNOTATE
		# Find exonic sequences
		for x in exon_weight_intervals:
			if x.type == 'I':
				plt.plot(np.arange(start=x.start,stop=x.stop),-1*np.ones(x.stop-x.start),linewidth=1,color='black')
			elif x.type == 'A':
				plt.plot(np.arange(start=x.start,stop=x.stop),-1*np.ones(x.stop-x.start),linewidth=2,color='grey')
			elif x.type == 'C':
				plt.plot(np.arange(start=x.start,stop=x.stop),-1*np.ones(x.stop-x.start),linewidth=4,color='silver')
		# Find cleavage sites
		for x in gene.txend:
			plt.plot([x],[-1],'r|')
		# Show splice-sites
		for j in range(len(gene.introns)):
			plt.plot(np.arange(start=gene.introns[j][0],stop=gene.introns[j][1]),(-2*j-4)*np.ones(gene.introns[j][1]-gene.introns[j][0]),color='darkgoldenrod')
		
		plt.legend()
		plt.xlabel('Position from TSS (nt)')
		plt.ylabel('Coverage')
		plt.title(gene.time[i])
		if len(saveFig) > 0:
			plt.savefig(saveFig+str(gene.time[i])+'.png',dpi=400)
			plt.close()
		else:
			plt.show()"""

def color_generator():
	# Define a list of colors you want to cycle through
	colors = ['black', 'red', 'green', 'blue', 'orange', 'purple']
		
	# Create an infinite loop over the list of colors
	color_cycle = cycle(colors)

	# Yield colors one by one from the cycle
	while True:
		yield next(color_cycle)

plot_config = {}
plot_config['normalize'] = False
plot_config['model'] = True
plot_config['normalize_param'] = {}
plot_config['gene_label'] = True
plot_config['splicing'] = False
plot_config['scale_y_axis'] = False
plot_config['spacing'] = 20

def combinedPlot(gene:Gene,beta:np.ndarray,savename:str|Path,config:dict,model:dict[str,Model]={}):
	"""
	combinedPlot creates a bigwig like plot of coverage with modeled fits (toggleable)

	Inputs:
	gene : SKaTERGene object
	beta : timepoint weights
	savename : name of output file
	config : parameters used to create plot (from plot_config)
	"""
	# Parameters
	num_timepoints = len(gene.time)
	nt = np.arange(max(gene.txend)+gene.bonus)[::config['spacing']]
	if config['normalize']:
		contamination = ((config['normalize_param']['gamma']-config['normalize_param']['a'])/(max(config['normalize_param']['gamma'])-config['normalize_param']['a']))*config['normalize_param']['c']
		num_timepoints = num_timepoints - 1
	data = {}
	for i in range(num_timepoints):
		if config['normalize']:
			data[i] = gene.cov[i+1][::config['spacing']]*beta[i+1] - gene.cov[0][::config['spacing']]*beta[0]*contamination[i+1]
		else:
			data[i] = gene.cov[i][::config['spacing']]*beta[i]

	# Create separate subplots for each timepoint
	if config['gene_label']:
		fig, axs = plt.subplots(num_timepoints+1, 1, sharex=True, figsize=(10, 6))
	else:
		fig, axs = plt.subplots(num_timepoints, 1, sharex=True, figsize=(10, 6))
	# Plot the data for each timepoint as solid bars
	bar_width = config['spacing']

	# Calculate the common y-axis limits
	global_min = min(np.min(data[timepoint]) for timepoint in range(num_timepoints))
	global_max = max(np.max(data[timepoint]) for timepoint in range(num_timepoints))
	for i in range(num_timepoints):
		axs[i].bar(nt, data[i], width=bar_width, align='center', color='skyblue',antialiased='none')
		if config['normalize']: axs[i].set_ylabel(str(gene.time[i+1]))
		else: axs[i].set_ylabel(str(gene.time[i]))
		if config['scale_y_axis']: axs[i].set_ylim(global_min, global_max)  # Set the same y-axis limits for all subplots

		# Remove spines and ticks
		axs[i].spines['top'].set_visible(False)
		axs[i].spines['right'].set_visible(False)
		axs[i].spines['bottom'].set_visible(False)
		axs[i].spines['left'].set_visible(False)
		axs[i].tick_params(axis='both', which='both', length=0)

		#axs[i].plot(nt, model_curve, color='orange')
		if config['model']:
			cg = color_generator()
			for k,m in model.items():
				y = next(cg)
				if config['normalize']:
					#axs[i].plot(nt,gene.model[k].cov[i+1][::config['spacing']]*beta[i+1],label=k,linewidth=0.8,color=y)
					axs[i].plot(nt,m.cov[i+1][::config['spacing']],label=k,linewidth=0.8,color=y)
				else:
					#axs[i].plot(nt,gene.model[k].cov[i][::config['spacing']]*beta[i],label=k,linewidth=0.8,color=y)
					axs[i].plot(nt,m.cov[i][::config['spacing']],label=k,linewidth=0.8,color=y)
	if config['gene_label']:
		# Add genome label
		exon_weight_intervals = get_weight_intervals(gene.introns,gene.txend)
		
		for x in exon_weight_intervals:
			if x.type == 'I':
				axs[-1].plot(np.arange(start=x.start,stop=x.stop),np.zeros(x.stop-x.start),linewidth=1,color='black')
			elif x.type == 'A':
				axs[-1].plot(np.arange(start=x.start,stop=x.stop),np.zeros(x.stop-x.start),linewidth=2,color='grey')
			elif x.type == 'C':
				axs[-1].plot(np.arange(start=x.start,stop=x.stop),np.zeros(x.stop-x.start),linewidth=4,color='silver')
		# Find cleavage sites
		for x in gene.txend:
			axs[-1].plot([x],[0],'r|')
		y_min = -1
		if config['splicing']:
			# Show splice-sites
			for j in range(len(gene.introns)):
				axs[-1].plot(np.arange(start=gene.introns[j][0],stop=gene.introns[j][1]),(-2*j-2)*np.ones(gene.introns[j][1]-gene.introns[j][0]),color='darkgoldenrod')
			y_min = -2*j-3
		axs[-1].set_ylim(y_min,1)

		# Remove spines and ticks
		axs[-1].spines['top'].set_visible(False)
		axs[-1].spines['right'].set_visible(False)
		#axs[-1].spines['bottom'].set_visible(False)
		axs[-1].spines['left'].set_visible(False)
		axs[-1].tick_params(axis='y', which='both', length=0)

	# Add x-axis label to the last subplot
	axs[-1].set_xlabel("Distance from TSS")

	# Add legend
	#if config['model']: plt.legend() NOTE: TEST UNCOMMENTING THIS

	# Adjust layout
	plt.tight_layout()
	plt.subplots_adjust(hspace=0.2)

	# Show the plots
	plt.savefig(savename,dpi=400)
	plt.close()

bar_config = {}
bar_config['n_rows'] = 3
bar_config['height'] = 10
bar_config['dpi'] = 100
bar_config['model'] = True
bar_config['model_contamination'] = False
bar_config['normalize_param'] = {}

def junctionalPlot(gene:Gene,beta:np.ndarray,savename:str,config:dict,model:dict[str,Model]={}):
	"""
	junctionalPlot creates a set of barplots of junctional coverage for each timepoint and the modeled coverage (togglable)

	Inputs:
	gene : SKaTERGene object
	beta : timepoint weights
	savename : output path
	config : bar_config dictionary
	"""
	num_plots = len(gene.jct)
	num_rows = config['n_rows']
	num_cols = (num_plots + num_rows - 1) // num_rows

	# Calculate the figure size based on the number of columns
	fig_width = 4 * num_cols
	fig_height = config['height']
	fig, axes = plt.subplots(nrows=num_rows, ncols=num_cols, figsize=(fig_width, fig_height))

	for i, (k, values) in enumerate(gene.jct.items()):
		row = i // num_cols
		col = i % num_cols
		x = np.arange(len(values))
		ax = axes[row, col] # type: ignore
		ax.bar(x, values*beta, tick_label=gene.time, label="Data",color='skyblue')

		if config['model']:
			cg = color_generator()
			for n,m in model.items():
				if config['model_contamination']: 
					multiplier = ((config['normalize_param']['gamma']-config['normalize_param']['a'])/(max(config['normalize_param']['gamma'])-config['normalize_param']['a']))*config['normalize_param']['c']
					con = multiplier*values[0]*beta[0]
				else: con = np.zeros(len(gene.time))
				y = next(cg)
				ax.plot(x, m.jct[k] + con, linestyle='-', label=n,color=y)
		
		if k[-1] == 'J': ax.set_title(f"Coordinate: ({k[0]},{k[1]}), Label: {k[-1]}")
		else: ax.set_title(f"Coordinate: {k[0]}, Label: {k[-1]}")
		
		ax.set_xlabel("Timepoints")
		ax.set_ylabel("Coverage")
		ax.legend()

	# Remove any empty subplots
	for i in range(num_plots, num_rows * num_cols):
		row = i // num_cols
		col = i % num_cols
		fig.delaxes(axes[row, col])# type: ignore

	plt.tight_layout()
	plt.savefig(savename,dpi=config['dpi'])

def evolutionPlot(param:ParameterEvolution,path:Path,name:str) -> None:
	# Assume path is a pathlib Path.
	param.concat()
	# Plot G, vn, vb
	plt.figure()
	plt.plot(param.gen,np.log10(param.Gs)-2,'.',label='Gs',markersize=1)
	plt.plot(param.gen,np.log10(param.Gb)-2,'.',label='Gb',markersize=1)
	plt.plot(param.gen,np.log10(param.vn),'.',label='vn',markersize=1)
	plt.plot(param.gen,np.log10(param.vb),'.',label='vb',markersize=1)
	plt.xlabel('generation')
	plt.ylabel('log10(v); log10(G)-2')
	plt.legend()
	plt.title(name+' init')
	plt.savefig(path / f'{name}_init.png',dpi=100)
	plt.close()

	# Plot v
	n_v = len(param.v[0])
	counter = -1
	for i in range(n_v):
		if i % 4 == 0:
			if counter >= 0:
				plt.legend()
				plt.savefig(path / f'{name}_lambda_{counter}.png',dpi=100)
				plt.close()
			counter += 1
			plt.figure()
			plt.xlabel('generation')
			plt.ylabel('log10(lambda)')
			plt.title(f'{name} lambda {counter}')
		if type(param.v) == np.ndarray:
			plt.plot(param.gen,np.log10(param.v[:,i]),'.',label=f'v{i}',markersize=1)
		else: raise Exception('param.v is not np.ndarray')
	plt.legend()
	plt.savefig(path / f'{name}_lambda_{counter}.png',dpi=100)
	plt.close()

	# Plot pol II
	n_pol = len(param.pol[0])
	counter = -1
	for i in range(n_pol):
		if i % 4 == 0:
			if counter >= 0:
				plt.legend()
				plt.savefig(path / f'{name}_PolII_{counter}.png',dpi=100)
				plt.close()
			counter += 1
			plt.figure()
			plt.xlabel('generation')
			plt.ylabel('nt/min')
			plt.title(f'{name} Elongation Rate {counter}')
		if type(param.pol) == np.ndarray:
			plt.plot(param.gen,param.pol[:,i],'.',label=f'ER{i}',markersize=1)
		else: raise Exception('param.pol is not np.ndarray')
	plt.legend()
	plt.savefig(path / f'{name}_PolII_{counter}.png',dpi=100)
	plt.close()
	
	# Plot contamination
	plt.figure()
	plt.plot(param.gen,np.log10(param.c),'.',label='C',markersize=1)
	plt.plot(param.gen,np.log10(param.k),'.',label='K',markersize=1)
	plt.xlabel('generation')
	plt.ylabel('log10(C); alpha; log10(K)')
	plt.legend()
	plt.title(name+' contamination')
	plt.savefig(path / f'{name}_contamination.png',dpi=100)
	plt.close()

	# Plot RSS scores
	plt.figure()
	plt.ylim(np.log10(min(param.scores)-1),np.log10(min(param.scores[param.gen == 0]+1)))
	plt.plot(param.gen,np.log10(param.scores),'.',markersize=1)
	plt.xlabel('generation')
	plt.ylabel('log10(RSS)')
	plt.title(name+' RSS')
	plt.savefig(path / f'{name}_rss.png',dpi=100)
	plt.close()