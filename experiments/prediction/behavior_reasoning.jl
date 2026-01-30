### A Pluto.jl notebook ###
# v0.19.4

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
end

# ╔═╡ 70db7f44-8bba-4cc6-9d03-60b85319f1bd
using Pkg; Pkg.activate("../../dev")

# ╔═╡ c17b88f1-7d0b-441e-980a-61cee0878614
using PlutoUI

# ╔═╡ cce4ec3b-931d-4468-8bb3-7b9787434260
using FileIO

# ╔═╡ e5f85fff-47f6-405b-9d4a-edd3200c2d5a
using BSON

# ╔═╡ e0248f10-e2a2-4bba-b86a-d7e3d52f52ac
 using HDF5

# ╔═╡ 488787ff-4f7f-42b5-8462-11e36a473ce6
using Random

# ╔═╡ 9b5e5b59-759a-48a7-94f5-4c0c1bb726e4
using LinearAlgebra

# ╔═╡ 38cc281c-124a-44b6-b2da-007f050e60c2
using SerotoninNetworks

# ╔═╡ fb57e721-91c2-4ae0-b516-c65d3bac66be
using StatsBase: mean, median

# ╔═╡ 7ae1f8e7-7ddd-4fcd-bf9c-acae1d7488f2
using CairoMakie

# ╔═╡ 713c4727-64bb-4ee4-b94c-6d718aec6f46
using Clustering

# ╔═╡ 385f5b84-cd21-435b-af9c-33676d4b5f70
import StatsBase

# ╔═╡ 13ff6a6f-4a4c-4bb6-b1d0-49ecc6a04e5a
stats = StatsBase

# ╔═╡ 1d5f6399-15a4-42ef-9207-1f8cab07290b
module tools include("./utils.jl") end

# ╔═╡ 3cc2994e-f759-4d12-a6be-2f7916a1b9ee
md"""
# Analiyze K and Lambda 

We factor behavioral data in order to choose the optimal K and Lambda for generalization.
"""

# ╔═╡ a8a59aa4-a0a4-4745-93ec-9036ed1ab7c5
md"""
## Errors For Change in K
"""

# ╔═╡ 4452efc3-c911-481a-b2cc-1a48a2c3f668
#create the spaced values for the X = K axis
function makeK()
	kVals = []
	for k in 4:2:18
		push!(kVals, k)
	end
	
	for k2 in 20: 10: 300
		push!(kVals, k2)
	end

	for k3 in 320: 20: 1300
		push!(kVals, k3)
	end
	return kVals
end

# ╔═╡ 671ed330-6169-4534-8d7a-dce9fb195aa6
function plotForAllK()
	xAxis = makeK()
	x = Float64.(xAxis)
	
	errors100 = Vector{Float32}([0.8469126, 0.82058996, 0.8186789, 0.7702022, 0.80273694, 0.73664343, 0.7782194, 0.7857748,0.73722, 0.7575105, 0.739798, 0.6857392, 0.77111703, 0.71797574, 0.6638033, 0.67553073, 0.74417984, 0.66009265, 0.70999414, 0.6417353, 0.6925206, 0.68221474, 0.69340724, 0.6402663, 0.71482444, 0.6589478, 0.6665416, 0.65098035, 0.6408982, 0.69009846, 0.6761508, 0.6355755, 0.6984321, 0.6183662, 0.65043896, 0.63089156, 0.66552186, 0.61856306, 0.64409167, 0.67613, 0.63868165, 0.66882896, 0.63169485, 0.62680566, 0.6336824, 0.65450317, 0.60416543, 0.6189229, 0.6331388, 0.60832036, 0.62177867, 0.6165226, 0.64692605, 0.6153062, 0.6441716, 0.64162153, 0.6301465, 0.6179201, 0.6224792, 0.63407916, 0.6398062, 0.6082923, 0.63036466, 0.62720394, 0.6432932, 0.65399086, 0.6181, 0.6425195, 0.6546198, 0.638612, 0.6379378, 0.61196023, 0.6478729, 0.6370727, 0.61658067, 0.6444863, 0.6318418, 0.62458575, 0.6258658, 0.62755376, 0.64241767, 0.6167826, 0.63424295, 0.64402217, 0.6440152, 0.62988245, 0.6114561])

	errors30 = Vector{Float32}([0.85375303, 0.83866847, 0.8206693, 0.8111077, 0.80392885, 0.7929515, 0.79070437, 0.76384425, 0.76858723, 0.7559919, 0.7389878, 0.72510904, 0.7053851, 0.7186825, 0.7034671, 0.7037227, 0.6921232, 0.67903435, 0.6878216, 0.6729753, 0.6821154, 0.6796341, 0.72490305, 0.67559785, 0.657629, 0.65437824, 0.65660834, 0.65004545, 0.6728213, 0.6334677, 0.65075207, 0.6301658, 0.6342994, 0.64935106, 0.64619917, 0.6232026,0.6251998, 0.6129371, 0.6356393, 0.64965755, 0.6143617, 0.63692033, 0.63235533, 0.62055176, 0.62385863, 0.6159714, 0.60391843, 0.5957163, 0.61433184, 0.5962978, 0.60283214, 0.609216, 0.58893234, 0.6196643, 0.6013699, 0.6132421, 0.5998086, 0.58648765, 0.58838505, 0.60396785, 0.61347085, 0.58777237, 0.59911895, 0.5991466, 0.59523267, 0.6160953, 0.5929585, 0.58883387, 0.6166172, 0.5729213, 0.5863747, 0.56732196, 0.57330203, 0.5804523, 0.56709754, 0.58270615, 0.60422766, 0.5949954, 0.60215366, 0.59080046, 0.60245615, 0.6075702, 0.6173462, 0.58491665, 0.55311984, 0.6089244, 0.5932132])

	errorsADAM = Vector{Float32}([0.87264293, 0.8465773, 0.8236581, 0.8130493, 0.79959095, 0.79338366, 0.78638136, 0.7667521, 0.7761658, 0.75353473, 0.7299678, 0.70520025, 0.7091497, 0.6923308, 0.68116254, 0.6691368, 0.65400285, 0.66997564, 0.6621977, 0.66864485, 0.6466609, 0.66057205, 0.6381094, 0.6391006, 0.6337631, 0.6338849, 0.6183152, 0.6401205, 0.62079376, 0.6074001, 0.61240196, 0.6067883, 0.60411537, 0.60303813, 0.5901207, 0.60828894, 0.6054845,0.5748628, 0.5779271, 0.59784937, 0.59243447, 0.58152497, 0.5855706, 0.5928106, 0.58672976, 0.59111017, 0.5668495, 0.56870484, 0.5819563, 0.54673874, 0.5743924, 0.58162165, 0.5590808, 0.5765937, 0.57895213, 0.56694686, 0.57087624, 0.54997784, 0.55277824, 0.5677217, 0.5616998, 0.5611124, 0.5702758, 0.57033503, 0.568493, 0.5431687, 0.56847775, 0.54195493, 0.55224246, 0.5523945, 0.5486482, 0.5529737, 0.55668664, 0.56556916, 0.5594028, 0.5720711, 0.5457715, 0.5497749, 0.55041516, 0.53702396, 0.5482921, 0.54438025, 0.547063, 0.5349238, 0.5609106, 0.5408945, 0.5287934])


	fig = Figure()
	Axis(fig[1, 1], xlabel = "Values of K", ylabel = "Test Error",
    title = "Test Error for changing K < 1300")
	lines(x, Float64.(errors30), color = :green, linewidth = 4, label = "Test Error 30 iterations")
	lines!(x, Float64.(errors100), color = :mediumblue, linewidth = 4,  label = "Test Error 100 iterations")
	lines!(x, Float64.(errorsADAM), color = :red3, linewidth = 4,  label = "Test Error 50 iterations (ADAM optimizer)")
	axislegend()
	current_figure()
end

# ╔═╡ f3583149-06ee-4b23-bbe9-2d329f454433
plotForAllK()

# ╔═╡ e7393775-4332-4fa1-990c-50de650c410b
#create the spaced values for the X = K axis
function makeKsmall()
	kVals = []
	for k in 4:2:18
		push!(kVals, k)
	end
	
	for k2 in 20: 10: 300
		push!(kVals, k2)
	end
	return kVals
end

# ╔═╡ 9e157ff6-6506-4161-9d05-4276148ad372
function makeKsmallErrors()
	kVals = []
	for k in 1:1:19
		push!(kVals, k)
	end
	
	for k2 in 20: 10: 300
		push!(kVals, k2)
	end
	return kVals
end

# ╔═╡ ff4fecc9-c09b-493f-85f3-17fca3c1a0a0
function makeKsmallErrors2()
	kVals = []
	for k in 1:2:19
		push!(kVals, k)
	end
	
	for k2 in 20: 10: 300
		push!(kVals, k2)
	end
	return kVals
end

# ╔═╡ 9f9f7c41-b30b-4f18-9b42-9dc1344655c5
function plotForSmallK()
	xAxis = makeKsmall()
	x = Float64.(xAxis)

	
	
	errors100 = Vector{Float32}([0.8469126, 0.82058996, 0.8186789, 0.7702022, 0.80273694, 0.73664343, 0.7782194, 0.7857748,0.73722, 0.7575105, 0.739798, 0.6857392, 0.77111703, 0.71797574, 0.6638033, 0.67553073, 0.74417984, 0.66009265, 0.70999414, 0.6417353, 0.6925206, 0.68221474, 0.69340724, 0.6402663, 0.71482444, 0.6589478, 0.6665416, 0.65098035, 0.6408982, 0.69009846, 0.6761508, 0.6355755, 0.6984321, 0.6183662, 0.65043896, 0.63089156, 0.66552186,])

	errors30 = Vector{Float32}([0.85375303, 0.83866847, 0.8206693, 0.8111077, 0.80392885, 0.7929515, 0.79070437, 0.76384425, 0.76858723, 0.7559919, 0.7389878, 0.72510904, 0.7053851, 0.7186825, 0.7034671, 0.7037227, 0.6921232, 0.67903435, 0.6878216, 0.6729753, 0.6821154, 0.6796341, 0.72490305, 0.67559785, 0.657629, 0.65437824, 0.65660834, 0.65004545, 0.6728213, 0.6334677, 0.65075207, 0.6301658, 0.6342994, 0.64935106, 0.64619917, 0.6232026,0.6251998,])


	errors30Flattened = Vector{Float32}([0.85375303, 0.83866847, 0.8206693, 0.8111077, 0.80392885, 0.7929515, 0.79070437, 0.76384425, 0.76858723, 0.7559919, 0.7389878, 0.72510904, 0.7053851, 0.7186825, 0.7034671, 0.7037227, 0.6921232, 0.67903435, 0.6878216, 0.6729753, 0.6821154, 0.6796341, 0.72490305, 0.67559785, 0.657629, 0.65437824, 0.65660834, 0.65004545, 0.6728213, 0.6334677, 0.65075207, 0.6301658, 0.6342994, 0.64935106, 0.64619917, 0.6232026, 0.6251998])

	errors50 = Vector{Float32}([0.8418394, 0.82398224, 0.8066549, 0.8024235, 0.7856707, 0.75037694, 0.76385415, 0.7469445 ,0.775059, 0.7337958, 0.72878903, 0.71705425, 0.7028066, 0.7235079, 0.67875916, 0.695289, 0.6786978, 0.6474789, 0.6622247, 0.646214, 0.67248064, 0.66320246, 0.6946776, 0.63568264, 0.64054525, 0.6444316, 0.6394242, 0.60654306, 0.63820726, 0.62234634, 0.62871456, 0.63243186, 0.628539, 0.6163268, 0.62222314, 0.6225203, 0.6369632])


	errorsADAM = Vector{Float32}([0.87264293, 0.8465773, 0.8236581, 0.8130493, 0.79959095, 0.79338366, 0.78638136, 0.7667521, 0.7761658, 0.75353473, 0.7299678, 0.70520025, 0.7091497, 0.6923308, 0.68116254, 0.6691368, 0.65400285, 0.66997564, 0.6621977, 0.66864485, 0.6466609, 0.66057205, 0.6381094, 0.6391006, 0.6337631, 0.6338849, 0.6183152, 0.6401205, 0.62079376, 0.6074001, 0.61240196, 0.6067883, 0.60411537, 0.60303813, 0.5901207, 0.60828894, 0.6054845])

	fig2 = Figure()
	ax = Axis(fig2[1, 1], xlabel = "Values of K", ylabel = "Test Error",
    title = "Test Error for changing K < 300")

	
	lines!(x, Float64.(errors30), color = :green, linewidth = 4, label = "Test Error 30 iterations")
	
	lines!(x, Float64.(errors30Flattened), color = :limegreen, linewidth = 4, label = "Test Error 30 iterations (flattened)")

	lines!(x, Float64.(errors50), color = :orange, linewidth = 4, label = "Test Error 50 iterations")
	
	lines!(x, Float64.(errors100), color = :mediumblue,linewidth = 4,  label = "Test Error 100 iterations")
	
	lines!(x, Float64.(errorsADAM), color = :red3,linewidth = 4,  label = "Test Error 50 iterations (ADAM optimizer)")

	axislegend()
	current_figure()

end

# ╔═╡ 9ee54a16-becb-4d5a-bb21-b90fafa72aae
plotForSmallK()

# ╔═╡ b2652e3f-b5d9-4b26-92bb-e17d1928ae05
function errorBars()
	xAxis = makeKsmallErrors()
	xAxis2 = makeKsmallErrors2()
	x = Float64.(xAxis)
	x2 = Float64.(xAxis2)
	
	seed_change = [0.9999604, 0.9722707, 0.9894832, 0.9606839, 0.97590804, 0.94020295, 0.8630761, 0.8647547, 0.85716844, 0.8383461, 0.826202, 0.8458783, 0.85653883, 0.79487693, 0.8199113, 0.7961234, 0.8142879, 0.79797137, 0.8076307, 0.82209086, 0.8053466, 0.7818136, 0.7739923, 0.76588064, 0.75571245, 0.7676981, 0.7543486, 0.7658718, 0.74177456, 0.74014056, 0.76176363, 0.7475422, 0.75154054, 0.7444895, 0.74558234, 0.74948376, 0.76543003, 0.7450797, 0.7463189, 0.7554125, 0.7346477, 0.751157, 0.7493752, 0.74631417, 0.7456514, 0.74847263, 0.73589736, 0.73902196, 0.9998496, 0.99848855, 0.99136555, 0.9678259, 0.9598794, 0.885908, 0.8617912, 0.8662803, 0.85899234, 0.8610992, 0.8506382, 0.8274299, 0.8119691, 0.8147812, 0.8180648, 0.8114962, 0.79465294, 0.81115776, 0.80749464, 0.8224649, 0.76592296, 0.7749147, 0.781311, 0.75495094, 0.74347615, 0.76438797, 0.7620152, 0.7463272, 0.74374, 0.7439262, 0.7401903, 0.7390253, 0.7352178, 0.7465281, 0.7470345, 0.76550436, 0.736057, 0.73617905, 0.7242226, 0.7311728, 0.7500093, 0.7355976, 0.73537266, 0.7432122, 0.74671453, 0.7179839, 0.7442969, 0.7433242, 1.0003424, 0.9856987, 0.97562563, 0.8975689, 0.890994, 0.8727385, 0.94981664, 0.8985901, 0.86093676, 0.8476527, 0.8607968, 0.8427383, 0.8305502, 0.81834877, 0.82998717, 0.83062065, 0.8128567, 0.8037158, 0.8038088, 0.825207, 0.79557794, 0.8023855, 0.7822743, 0.772376, 0.7715431, 0.77382267, 0.75610256, 0.765288, 0.75819033, 0.75983393, 0.76395386, 0.74152035, 0.7693725, 0.75469923, 0.7552132, 0.7428529, 0.73876566, 0.7494619, 0.72947145, 0.75035095, 0.7314506, 0.73301256, 0.75289935, 0.74806386, 0.7407323, 0.74587786, 0.75329983, 0.736108]

	seed_change300 = [0.97590053, 0.8776195, 0.94827914, 0.8442285, 0.79376364, 0.8187162, 0.8873399, 0.9093145, 0.8042633, 0.77067864, 0.79995257, 0.8430968, 0.8493719, 0.8469242, 0.87527615, 0.82339513, 0.8610206, 0.9135415, 0.72914463, 0.93671024, 0.8551048, 0.86150837, 0.80183005, 0.7806228, 0.72210705, 0.8564595, 0.9028155, 0.9541801, 0.7808012, 0.8058017, 0.8422829, 0.75860184, 0.70476806, 0.7085822, 0.79012436, 0.9090135, 0.764017, 0.8635571, 0.7135548, 0.9178359, 0.885902, 0.8566684, 0.8213267, 0.8085706, 0.7561476, 0.76781243, 0.7542812, 0.76830065, 0.729692, 0.75556225, 0.80915946, 0.72712374, 0.7970057, 0.69069725, 0.6587391, 0.6269282, 0.655704, 0.6397371, 0.62756765, 0.62381124, 0.65118814, 0.6395967, 0.62256646, 0.64782137, 0.638485, 0.63932955, 0.6311052, 0.6560006, 0.65747756, 0.624781, 0.60929626, 0.66136736, 0.61724406, 0.6708531, 0.62424487, 0.63270926, 0.6272769, 0.66214466, 0.9999998, 0.9565804, 0.854694, 0.8638461, 0.82267445, 0.81909907, 0.7855651, 0.79175556, 0.7660652, 0.7403325, 0.77509, 0.7225018, 0.67458457, 0.7820255, 0.69219416, 0.660295, 0.90874404, 0.8378222, 0.70999706, 0.63871264, 0.64053416, 0.64409155, 0.6257891, 0.63615835, 0.95744306, 0.6572131, 0.63544756, 0.6411518, 0.6485431, 0.66869843, 0.6605166, 0.6457846, 0.6112985, 0.613399, 0.656248, 0.6323232, 0.64762086, 0.6118261, 0.6402945]

	seed1 = seed_change[1:(length(xAxis))]
	seed2 = seed_change[(length(xAxis) + 1):(length(xAxis) * 2)]
	seed3 = seed_change[(length(xAxis) * 2 + 1): length(seed_change)]

	seed1300 = seed_change300[1:(length(xAxis2))]
	seed2300 = seed_change300[(length(xAxis2) + 1):(length(xAxis2) * 2)]
	seed3300 = seed_change300[(length(xAxis2) * 2 + 1): length(seed_change300)]
	
	errors = Dict()
	errors300 = Dict()
	index = 1
	for key in xAxis
		errors[key] = [seed1[index], seed2[index], seed3[index]] 
		index = index + 1
	end

	index = 1
	for key in xAxis2
		errors300[key] = [seed1300[index], seed2300[index], seed3300[index]] 
		index = index + 1
	end
		
	means = []
	high_low = []

	for key in xAxis
		sorted = sort(errors[key])
		append!(means, StatsBase.mean(errors[key]))
		append!(high_low, sorted[3] - sorted[1])
	end

	means300 = []
	high_low300 = []

	print(errors300[100])

	for key in xAxis2
		sorted = sort(errors300[key])
		print(sorted[3] - sorted[1])
		println(key)
		append!(means300, StatsBase.mean(errors300[key]))
		append!(high_low300, sorted[3] - sorted[1])
	end

	# create the figure and plot the line
	fig2 = Figure()
	ax = Axis(fig2[1, 1], xlabel = "K", ylabel = "Errors",
    title = "Change in test  over changing k")
	ax.xticks = 0:25:300
	
	
	# errorbars!(
	# 	x, Float64.(means), Float64.(high_low), color = range(0, 1, length = length(x)),whiskerwidth = 10, linewidth=2,  label="Range of Accuracy values")


	errorbars!(
		x, Float64.(means), Float64.(high_low), color= :green ,whiskerwidth = 5, linewidth=2, label= "Range of Accuracy values")

	# errorbars!(
	# 	x2, Float64.(means300), Float64.(high_low300), color= :red ,whiskerwidth = 5, linewidth=2, label= "Range of Accuracy values")


	scatter!(x, Float64.(means), color= :black)
	# scatter!(x2, Float64.(means300), color= :grey)
	
	fig2[1, 2] = Legend(fig2, ax, framevisible = false)
	current_figure()
end

# ╔═╡ 29da57da-9e33-48f7-a5d2-326c6bba2bca
errorBars()

# ╔═╡ fdc130eb-47fc-494e-bfb9-bd7f2511c0bf
# add error bars

# ╔═╡ f113c40e-95bb-45ee-b298-df5c7111de41
md"""
## Errors For Change in Lambda
"""

# ╔═╡ b5ea5695-7d51-4c35-81aa-1b8bc533f5a7
function plotLambdaShort()
	xAxis = [1,2,3,4,5,6]
	x = Float64.(xAxis)


	# K = 30
	error50 = [0.7505983, 0.7575279, 0.7585855, 0.79362357, 0.8749909, 0.99293524]
	
	error50train = [0.6332979, 0.6278, 0.659313123, 0.728741 , 0.85968, .992850]

	nonZero50 = [0.728, 0.658, 0.45933333, 0.222, 0.09, 0.014]

	error300 = [0.9477384, 1.082734, 0.8318603, 0.9380298, 0.8100503, 0.9999991]

	error300train = [0.467723, 0.466609514, 0.47973, 0.5589 , 0.7412438, 0.99293524]

	nonZero300 = [0.762, 0.71666664, 0.538, 0.316, 0.086, 0.009333333]


	
	k300by50error = [0.6594371, 0.6770034, 0.74495465, 0.7837658, 0.90451115, 0.9239385]
	
	k300by50nonZero = [0.63626665, 0.45646667, 0.21086666, 0.11093333, 0.048333332, 0.0176]

	k300by300error = [0.83659023, 0.90575415, 0.8028276, 0.67472506, 0.77325, 0.9214313]
	
	k300by300train = [0.14435665148484086,0.143856570492788, 0.17695909308811505,0.3499011575849773,0.6119998547753202, 0.9164488100443546]

	k300by300nonZero = [0.6806, 0.5578, 0.3392, 0.09493333, 0.022466667, 0.006733333]

	


	K = 300
	
	fig2 = Figure()
	ax = Axis(fig2[1, 1], xlabel = "lambda = 10^x", ylabel = "Test Error vs Non Zero %",
    title = "Test Error and % Non zero for changing lambda")

	
	lines!(x, Float64.(error50), color = :darkgreen, linewidth = 4, label = "Test Error 50 iterations")

	#lines!(x, Float64.(error50train), color = :green, linewidth = 4, label = "Train Error 50 iterations")
	
	lines!(x, Float64.(nonZero50), color = :limegreen, linewidth = 4, label = "Non Zero % for 50 iterations")

	lines!(x, Float64.(error300), color = :darkblue, linewidth = 4, label = "Test Error 300 iterations")

	#lines!(x, Float64.(error300train), color = :blue2, linewidth = 4, label = "Train Error 300 iterations")
	
	lines!(x, Float64.(nonZero300), color = :skyblue, linewidth = 4, label = "Non Zero % for 300 iterations")


	lines!(x, Float64.(k300by300error), color = :darkred, linewidth = 4, label = "Test Error 300 iterations k = 300")

	#lines!(x, Float64.(k300by300train), color = :red2, linewidth = 4, label = "Train Error 300 iterations k = 300")
	
	lines!(x, Float64.(k300by300nonZero), color = :pink, linewidth = 4, label = "Non Zero % for 300 iterationsk k = 300")


	
	lines!(x, Float64.(k300by50error), color = :darkorange, linewidth = 4, label = "Test Error 50 iterations k = 300")

	lines!(x, Float64.(k300by50nonZero), color = :orange, linewidth = 4, label = "Non Zero % for 50 iterationsk k = 300")


	
	fig2[1, 2] = Legend(fig2, ax, framevisible = false)
	current_figure()

end

# ╔═╡ 1658af13-d6ff-45f0-abf7-30cf8481c85a
plotLambdaShort()

# ╔═╡ f9731890-23ff-4148-a03a-56d88e70f17d
function plot_lambda_choice()
	xAxis = [1,2,3,4,5,6]
	x = Float64.(xAxis)


	# K = 30
	error50 = [0.7505983, 0.7575279, 0.7585855, 0.79362357, 0.8749909, 0.99293524]
	
	error50train = [0.6332979, 0.6278, 0.659313123, 0.728741 , 0.85968, .992850]

	nonZero50 = [0.728, 0.658, 0.45933333, 0.222, 0.09, 0.014]

	error300 = [0.9477384, 1.082734, 0.8318603, 0.9380298, 0.8100503, 0.9999991]

	error300train = [0.467723, 0.466609514, 0.47973, 0.5589 , 0.7412438, 0.99293524]

	nonZero300 = [0.762, 0.71666664, 0.538, 0.316, 0.086, 0.009333333]




	


	K = 300
	
	fig2 = Figure()
	ax = Axis(fig2[1, 1], xlabel = "lambda = 10^x", ylabel = "Test Error vs Non Zero %",
    title = "Test Error and % Non zero for changing lambda")

	
	lines!(x, Float64.(error50), color = :darkgreen, linewidth = 4, label = "Test Error 50 iterations")

	lines!(x, Float64.(error50train), color = :green, linewidth = 4, label = "Train Error 50 iterations")
	
	lines!(x, Float64.(nonZero50), color = :limegreen, linewidth = 4, label = "Non Zero % for 50 iterations")



	
	fig2[1, 2] = Legend(fig2, ax, framevisible = false)
	current_figure()

end

# ╔═╡ 06f0018b-2e3d-4fa5-a5f0-049ddc080c8f
plot_lambda_choice()

# ╔═╡ d5bcba28-88d8-4ff4-bbfd-c4cc6ada397c


# ╔═╡ c34730f1-2764-4baf-a027-1041a6e6b77a
md"""
## Proposed Lambda and K
"""

# ╔═╡ b8f4f03c-5a74-4b75-8a2f-cf7f7d019326
md"""
The goal is to minimize errors and maximize sparsity. From a biological standpoint, we do not want to venture into such a large K such that any benefits of looking at behavior will be negated by complexity. With this in mind, we set k = 30 and lambda = 10^4 to be our choice. This is because of how sparse the factors are while maintaining a reasonable test error.

"""

# ╔═╡ d6854005-d5e8-48be-952d-d9f3643ab89e
md"""
## Factors For Chosen K
"""

# ╔═╡ cf0bb783-a72a-4b4e-a214-53d1d6b04a74
md"""
##### Load Data
"""

# ╔═╡ 6338577d-2270-49f4-a4c5-4b04af966256
DATAPATH = joinpath(@__DIR__, "../../data/")

# ╔═╡ cbf10939-33a4-4190-a2a6-3119e99bde89
data = BSON.load(joinpath(DATAPATH, "cfos_factor_results_inputs.bson"));

# ╔═╡ f3930014-c5b9-4efa-bad9-8517bdc9d11d
params = data[:params]

# ╔═╡ f342e40b-d818-4354-8255-fefd5ad075a3
X = data[:X];

# ╔═╡ 96cf8c7a-4426-4a03-9ac4-f3a563bbd9dd
M = data[:M];

# ╔═╡ 331bfd99-8b6e-4732-87d6-86885f75317c
K_range = params.K_range

# ╔═╡ 72026c47-96c2-4591-9d38-a10419c73ff9
drugs = params.drugs

# ╔═╡ 4e1ae2cd-8407-4691-a0f1-3c0bfff579de
drug_ids = sort(unique(drugs))

# ╔═╡ 5e45e90d-766d-4702-8754-8462bbb10848
drug_colors = [:darkgreen, :red, :gray][[1, 1, 1, 2, 2, 1, 1, 2, 2, 3]]

# ╔═╡ 548cf2e9-df65-4405-b99a-afc3cac8f68c
drug_labels = ["2A", "2AC", "2C", "2A", "2C", "1A", "1B", "1A", "1B", "S"]

# ╔═╡ 337ee267-11bc-4b9f-ae71-b033e5d521f5
drug_order = sortperm(drugs)

# ╔═╡ 931c1a1d-3a29-4963-a6d3-a53cf93b2fa8
drugs[drug_order]

# ╔═╡ a30b2bd2-1410-4e8f-907f-33c73bef1c79
dims = params.dims

# ╔═╡ c04df971-f35b-444c-8a6c-a3cf44912931
md"""
## Plot Factors
"""

# ╔═╡ 9b1a2745-2579-4d9f-ae4c-c7e3d28328d1
function reorder(params...)
	K = size(params[1], 2)
	mags = [prod([norm(Wi[:, k]) for Wi in params]) for k in 1:K]
	factor_order = sortperm(mags, rev=true)
	return [Wi[:, factor_order] for Wi in params], mags[factor_order]
end

# ╔═╡ 3cb9bf3c-3f63-484b-8cf0-f14c542ec72d
function make_3d(hk)
	c = zeros(params[:num_voxels])
	c[data[:alive_voxels]] = hk
	return reshape(c, dims...) / StatsBase.quantile(abs.(hk), 0.999)
end

# ╔═╡ 93e68fe4-9d23-42be-bc8d-4751659af078
md"""
##### ** Change joint_name to test different factors **
"""

# ╔═╡ c281f0e0-97d5-4f84-8d57-0c1dbf8a56bd
joint_name = "best_low_k_2"

# ╔═╡ dfb9a4d4-b296-478c-9007-d56eb2c4e4d3
joint_results = BSON.load(joinpath(DATAPATH, "cfos_factor_results_$(joint_name).bson"));

# ╔═╡ 91abb6d4-b53d-480e-9cf9-3ba166db4834
(Wj, Hj, S, E, P), magsj = reorder(joint_results[:θ]...);

# ╔═╡ 125040cf-8245-46c0-bf1f-298cb0befc46
Hj[:, 1]

# ╔═╡ 9bc12f7b-0683-4db9-a643-3e29d23d329c
let
	fig = Figure(resolution=(600, 200))
	lines!(Axis(fig[1, 1]), Real.(joint_results[:hist])[1:end])
	fig
end

# ╔═╡ f4c77aea-dc3f-4110-9c04-6876288b05ba
K = 30

# ╔═╡ aa2e0c02-db66-41e6-a3fd-c9f5b24375b7
factor_titles = ["Mouse", "Moseq", "Position", "Epoch"]

# ╔═╡ c043b747-5371-4a58-8ca6-78ed6b774304
moseq_groups = h5open("../../data/behaviour/syllable_cluster.h5") do fid
	groups_raw = read(fid["labels"])
	group_ids_raw = sort(unique(groups_raw))

	map(g -> Dict(group_ids_raw .=> 1:length(group_ids_raw))[g], groups_raw)
end;

# ╔═╡ ad4372cf-a326-4fa8-8c4d-f6f3bc107892
factor_labels = [
	drugs,
	moseq_groups,
	nothing,
	nothing,
	nothing
]

# ╔═╡ 037687a8-c2fa-4fa6-80ca-602e64fbe15c
md"Component (joint): $(@bind kj PlutoUI.Slider(1:K; show_value=true))"

# ╔═╡ 0306630f-0723-4284-bf2a-f342e38aec7f
md"Slice: $(@bind z PlutoUI.Slider(1:maximum(dims[2]); show_value=true))"

# ╔═╡ 1dae88cc-036b-41f6-9844-535a5b8dc9d8
function make_component_plot(k)
	factors = (Wj, S, E, P)
	mags = [prod([norm(f[:, k]) for f in factors]) for k in 1:size(Wj, 2)]
	perm = sortperm(mags, rev=true)

	k0 = k
	k = perm[k]

	f = Figure(resolution=(800, 200), fontsize=8)
	axes = [Axis(f[1, i], xgridvisible=false, ygridvisible=false) 
		for i in 1:length(factors)]

	for (ax, W, title, ids) in zip(axes, factors, factor_titles, factor_labels)
		
		ax.xticks = [-1000]
		if isnothing(ids)
			order = Colon()
		else
			order = sortperm(ids)
		end
		
		if title == "Mouse"
			# Factor plot
			hidedecorations!(ax, ticks=false, ticklabels=false)
			factor_weights = [mean(W[drugs .== d, k]) for d in drug_ids]
			upper_lim = 2*maximum(factor_weights)
		
			# First a barplot
			barplot!(ax, drug_ids, factor_weights, 
				color=drug_colors, 
				strokewidth=1,
			)
		
			# Then a scatter plot
			scatter!(ax, 
				drugs .+ 0.2rand(length(drugs)) .- 0.1, 
				min.(W[:, k], upper_lim), 
				markersize=5, color=:black
			)
			
			ax.xticks = 1:10
			ax.xtickformat = xs -> drug_labels
		end

		if title == "Moseq"
			unique_ids = sort(unique(ids))
			splits = [findfirst(==(d), ids[order]) for d in unique_ids]
			splits = [splits; length(ids)]
			
			vlines!(ax, splits, color=(:black, 0.5), linewidth=0.5)
			for (s1, s2) in zip(splits[1:end-1], splits[2:end])
				vspan!(ax, [s1], [s2])
			end

			group_names = ["Rear", "Pause", "Dash", "", "Whisk", "Lurch", "", ""]

			ax.xticks = (splits[1:end-1] .+ splits[2:end]) / 2
			ax.xtickformat = xs -> group_names
		end

		if title != "Mouse"
			barplot!(ax, W[order, k], color=:black)
			xlims!(ax, 0.5, size(W, 1)+0.5)
		end
		
		ax.title = title
	end

	supertitle = Label(f[0, :], "Component $k, ($k0), $(mags[k])")
	
	return f
end

# ╔═╡ caa20b17-9c96-4746-b797-c53ea49ce51f
make_component_plot(kj)

# ╔═╡ e46fa341-bec4-4a61-9442-4c8490bd5c79
md"""
# Run Prediction To Further Validate K and Lambda

We factor behavioral data in order to validate our optimal choice of K and Lambda for generalization.
"""

# ╔═╡ f629e5ff-1e3a-4fc6-af1f-1afcde58abf8
md"""
### Score and Train Datasets
"""

# ╔═╡ e2969ff4-d52f-41f1-b58d-7f44c1691ed0
function get_best_score(scores)
	avg_scores = StatsBase.mean(scores, dims=2)[:]
	best_model = argmax(avg_scores)
	return best_model, avg_scores[best_model]
end

# ╔═╡ 88bb0010-1d00-41e7-9e68-9c3f51ec5c75
md"""
## Confusion Matrices
"""

# ╔═╡ f91b8212-bc00-4413-9a7d-407b95a0780a
VALIDATION_FOLDS = 101:103

# ╔═╡ 69dd42c8-9aea-4335-8c26-4b6a9b6f64f5
get_best_model(r) = tools.get_models()[get_best_score(r[3])[1]]

# ╔═╡ 112534fc-f377-48b1-b655-3cd0f305b684
# this is a List of Dictionaries 
C_group = Dict()

# ╔═╡ aafb8959-2beb-4c76-b79e-b1d41d91ede8
conf_keys = 0:3:12

# ╔═╡ b2d70afa-105f-48c9-9b98-efd2cac9c627
# let
# 	fig = Figure(resolution=(500, 400))
# 	ax = Axis(fig[1, 1])
	
# 	hm = heatmap!(ax, 
# 		feature_importance[:moseq].w', 
# 		colormap=:magma)
	
# 	Colorbar(fig[1, 2], hm)
# 	fig
# end

# ╔═╡ fa3a4a43-f0dd-4655-8f6c-d3362ec2acc8
md"""
# Conclusion

K = 30 Lambda_1 = 10^5 produces sparse enough data while maintaining good error. This is validated in training where we also learned setting a lower number of iterations optimized the output, the accuracy of 0.48 remains above moseq accuracy of 0.42 (when using 50 iterations). Thus, we validated the proposed values for K and Lambda 
"""

# ╔═╡ 409462fc-884d-4864-9374-09975d97129a
md"""
# Data Creation Utils
"""

# ╔═╡ 716fce5b-bb4a-4acb-b171-16800d890740
md"""
## Create Behavior Data
"""

# ╔═╡ 92fea346-b687-47ed-807c-0c553eddff6c
drug_names = ["2A", "2AC", "2C", "(2A)", "(2C)", "1A", "1B", "(1A)", "(1B)", ""]

# ╔═╡ fa9aa0a3-0ce4-4aff-bc5c-c7e0068b1426
md"""
## Load Raw Behavioral Data
"""

# ╔═╡ 75cbd2d9-66a3-4878-b635-d5b48034a159
ids = get_all_ids()

# ╔═╡ b030272a-abe5-4bfd-bf19-c1ae5c8dc276
NUM_POS = 10

# ╔═╡ 454a5cec-f2e3-450d-96af-625ed4215887
NUM_VEL = 10

# ╔═╡ de62aa0e-4ee5-4629-8e8b-5e0a24d6dc6e
NUM_EPOCH = 12

# ╔═╡ bd706862-a663-49d5-978b-425212943e56
mice = make_mice(
	ids; 
	num_position_bins=NUM_POS, 
	num_velocity_bins=NUM_VEL, 
	use_fos=false
)

# ╔═╡ ae3f1e96-9493-416f-90ff-16ee653e485d
num_mice = length(mice)

# ╔═╡ c2d787ab-d66a-4f1f-a639-7901b7238954
y = [m.drug for m in mice]

# ╔═╡ d313ec98-88c2-4f95-89ef-3e7ceed2b5c4
begin
	test_fold_dict = Dict()
	for add in 0:4
		add = add * 3
		VALIDATION_FOLDS = (101 + add): (103 + add)
		@show VALIDATION_FOLDS
		test_folds = append!([tools.StratifiedKFold(y; n_folds=5, shuffle=true, random_state=i) for i in VALIDATION_FOLDS]...)
		test_fold_dict[add] = test_folds
	end

	test_fold_dict
end


# ╔═╡ 5edd6e53-b983-45d6-8c91-62cdad350b85
num_classes = length(unique(y))

# ╔═╡ f09e6416-2916-4ddd-8d6a-ddccadbb375a
datadir(f) = joinpath("../../data/", f)

# ╔═╡ 081a3409-ba1e-4d9d-ba6b-898dd1c8e88a
make_data_matrix = op -> mapreduce(m -> reshape(op(m), 1, :), vcat, mice)

# ╔═╡ 073e7c09-2541-4208-bf08-79dca6e24edb
md"""
## Factor Data
"""

# ╔═╡ ccc54e52-f188-4626-b47b-735439426072
function get_factors()
	list_factors = []
	for index in 1:29
		# be sure to contain 2-30 folder before running this
		push!(list_factors, BSON.load("../../data/20-300/cfos_factor_results_behavior_run_$(index).bson")[:θ][1])
	end
	return list_factors
end


# ╔═╡ 66f59112-85f5-44c4-8309-b5215a48acdb
function create_dict_and_labels()
	feature_dict = Dict(:moseq => make_data_matrix(get_syllable_distribution),
	:moseq_epoch => make_data_matrix(m -> get_syllable_distribution(m, NUM_EPOCH)))
	
	labels = [:moseq,:moseq_epoch]
	factors = get_factors()
	behave_num = 1
	for factor in factors
		# create unique symbol, add to label and dict
		b_symbol = Symbol("behavior$(behave_num)")
		push!(labels, b_symbol)
		push!(feature_dict, b_symbol => factor)
		behave_num = behave_num + 1
	end
	return labels, feature_dict
end

# ╔═╡ 4d293e55-1af0-4304-8bf6-64f33b9fc9b4
labels, features = create_dict_and_labels()

# ╔═╡ a667f215-a073-4874-886d-ae04447ae749
begin
	results = Dict()
	for (k, X) in features
		results[k] = tools.train_classifier(X, y)
	end
end

# ╔═╡ 39722f9f-ccbe-46d6-85af-513463ebc9fa
begin
	for index in conf_keys
		tf = test_fold_dict[index]
		confusion = Dict()
		for (k, X) in features
			θ = get_best_model(results[k])
			C = zeros(num_classes, num_classes)
			for (train, test) in tf
				tools.fit!(θ, X[train, :], y[train])
				ŷ = tools.sk.predict(θ, X[test, :])
				for (yi, ŷi) in zip(y[test], ŷ)
					C[yi, ŷi] += 1
				end
			end
			C = C ./ sum(C, dims=2)
			acc = diag(C)
			confusion[k] = (C=C, acc=acc)
			# add dictionary to lsit of dictionaries
			C_group[index] = confusion
		end
	end
	"Confusion matrices computed"
end

# ╔═╡ 4b5a1953-e054-4859-aebd-6f111133ecb2
function make_confusion_plot()
	fig = Figure(resolution=(750, 500), fontsize=10)
	
	axes = [Axis(fig[i, j], xticklabelrotation=π/2) for j in 1:3, i in 1:2]

	hm = nothing
	for i in 1:6
		ax = axes[i]
		i = i + 10
		k = labels[i]
		(C, a) = C_group[0][k]
		
		hm = heatmap!(ax, C, 
			colorrange=(0, 1.0), colormap=:magma
		)
		ax.xticks = 1:10
		ax.xtickformat = xs -> drug_names
		ax.yticks = 1:10
		ax.ytickformat = ys -> drug_names
		
		ax.title = "$k : $(round(StatsBase.mean(a), digits=2))"
	end

	rowsize!(fig.layout, 1, Aspect(1, 1.0))
	rowsize!(fig.layout, 2, Aspect(1, 1.0))

	Colorbar(fig[1:2, 4], hm)
	
	return fig
end

# ╔═╡ fb40f084-63de-4847-b7a8-184f600d319f
make_confusion_plot()

# ╔═╡ 47233608-1d40-44fb-b35a-f5786bd8010c
function plot_acc_for_k()
	accuracy = Dict()
	acc_2 = []
	# loop through the accuracies
	for i in 3:31
		av_per_k = []
		for key in conf_keys
			confusion = C_group[key]
			k = labels[i]
			(C,a) = confusion[k]
			push!(av_per_k, round(StatsBase.mean(a), digits=2))
		end 
		append!(acc_2, av_per_k)
		accuracy[i] = av_per_k
	end

	# set up the moseq and epoch lines
	k = labels[1]
	(C,a) = C_group[0][k]
	mo_acc = round(StatsBase.mean(a), digits=2)

	k = labels[2]
	(C,a) = C_group[0][k]
	moepoc_acc = round(StatsBase.mean(a), digits=2)
	# create the k values
	xAxis = []
	moseq = []
	moepoc = []
	for k2 in 20: 10: 300
		push!(xAxis, k2)
		push!(moseq, mo_acc)
		push!(moepoc, moepoc_acc)
	end
	x = Float64.(xAxis)

	means = []
	high_low = []
	
	for key in 3:31
		sorted = sort(accuracy[key])
		append!(means, StatsBase.mean(accuracy[key]))
		append!(high_low, sorted[5] - sorted[1])
	end

	# create the figure and plot the line
	fig2 = Figure()
	ax = Axis(fig2[1, 1], xlabel = "K", ylabel = "Accuracy",
    title = "Change in Accuracy over changing k")
	ax.xticks = 0:25:300
	
	
	# errorbars!(
	# 	x, Float64.(means), Float64.(high_low), color = range(0, 1, length = length(x)),whiskerwidth = 10, linewidth=2,  label="Range of Accuracy values")


	errorbars!(
		x, Float64.(means), Float64.(high_low), color= :green,whiskerwidth = 5, linewidth=2, label= "Range of Accuracy values")


	lines!(x, Float64.(moseq), color = :black, linewidth = 3, label = "Moseq", linestyle = :dash)
	
	lines!(x, Float64.(moepoc), color = :red, linewidth = 3, label = "Moseq plus Epoc", linestyle = :dash)

	scatter!(x, Float64.(means), color= :black)
	
	fig2[1, 2] = Legend(fig2, ax, framevisible = false)
	current_figure()
		
end

# ╔═╡ 35c4d141-e5ca-44f0-8700-ddc0a4f31a71
 plot_acc_for_k()

# ╔═╡ 70cdfc96-e5ba-482c-9aff-631f1b89c793
num_datasets = length(features)

# ╔═╡ 83683443-eeae-48c6-a822-4ea2a8ce5e24
# behavior_factors = BSON.load("../../data/BSON30-200/cfos_factor_results_behavior_48.bson")[:θ][1];

# ╔═╡ 08bb1a53-36c4-44dc-bf0c-cd85d184bef6
factors_list = get_factors()

# ╔═╡ Cell order:
# ╠═70db7f44-8bba-4cc6-9d03-60b85319f1bd
# ╠═c17b88f1-7d0b-441e-980a-61cee0878614
# ╠═cce4ec3b-931d-4468-8bb3-7b9787434260
# ╠═e5f85fff-47f6-405b-9d4a-edd3200c2d5a
# ╠═e0248f10-e2a2-4bba-b86a-d7e3d52f52ac
# ╠═488787ff-4f7f-42b5-8462-11e36a473ce6
# ╠═9b5e5b59-759a-48a7-94f5-4c0c1bb726e4
# ╠═38cc281c-124a-44b6-b2da-007f050e60c2
# ╠═385f5b84-cd21-435b-af9c-33676d4b5f70
# ╠═fb57e721-91c2-4ae0-b516-c65d3bac66be
# ╠═7ae1f8e7-7ddd-4fcd-bf9c-acae1d7488f2
# ╠═13ff6a6f-4a4c-4bb6-b1d0-49ecc6a04e5a
# ╠═1d5f6399-15a4-42ef-9207-1f8cab07290b
# ╠═713c4727-64bb-4ee4-b94c-6d718aec6f46
# ╠═3cc2994e-f759-4d12-a6be-2f7916a1b9ee
# ╟─a8a59aa4-a0a4-4745-93ec-9036ed1ab7c5
# ╟─4452efc3-c911-481a-b2cc-1a48a2c3f668
# ╟─671ed330-6169-4534-8d7a-dce9fb195aa6
# ╠═f3583149-06ee-4b23-bbe9-2d329f454433
# ╠═e7393775-4332-4fa1-990c-50de650c410b
# ╠═9e157ff6-6506-4161-9d05-4276148ad372
# ╠═ff4fecc9-c09b-493f-85f3-17fca3c1a0a0
# ╠═9f9f7c41-b30b-4f18-9b42-9dc1344655c5
# ╠═9ee54a16-becb-4d5a-bb21-b90fafa72aae
# ╠═b2652e3f-b5d9-4b26-92bb-e17d1928ae05
# ╠═29da57da-9e33-48f7-a5d2-326c6bba2bca
# ╠═fdc130eb-47fc-494e-bfb9-bd7f2511c0bf
# ╟─f113c40e-95bb-45ee-b298-df5c7111de41
# ╟─b5ea5695-7d51-4c35-81aa-1b8bc533f5a7
# ╠═1658af13-d6ff-45f0-abf7-30cf8481c85a
# ╟─f9731890-23ff-4148-a03a-56d88e70f17d
# ╠═06f0018b-2e3d-4fa5-a5f0-049ddc080c8f
# ╠═d5bcba28-88d8-4ff4-bbfd-c4cc6ada397c
# ╟─c34730f1-2764-4baf-a027-1041a6e6b77a
# ╟─b8f4f03c-5a74-4b75-8a2f-cf7f7d019326
# ╟─d6854005-d5e8-48be-952d-d9f3643ab89e
# ╟─cf0bb783-a72a-4b4e-a214-53d1d6b04a74
# ╟─6338577d-2270-49f4-a4c5-4b04af966256
# ╠═cbf10939-33a4-4190-a2a6-3119e99bde89
# ╟─dfb9a4d4-b296-478c-9007-d56eb2c4e4d3
# ╟─91abb6d4-b53d-480e-9cf9-3ba166db4834
# ╟─f3930014-c5b9-4efa-bad9-8517bdc9d11d
# ╠═f342e40b-d818-4354-8255-fefd5ad075a3
# ╠═96cf8c7a-4426-4a03-9ac4-f3a563bbd9dd
# ╟─331bfd99-8b6e-4732-87d6-86885f75317c
# ╟─4e1ae2cd-8407-4691-a0f1-3c0bfff579de
# ╟─72026c47-96c2-4591-9d38-a10419c73ff9
# ╟─5e45e90d-766d-4702-8754-8462bbb10848
# ╟─548cf2e9-df65-4405-b99a-afc3cac8f68c
# ╟─337ee267-11bc-4b9f-ae71-b033e5d521f5
# ╟─931c1a1d-3a29-4963-a6d3-a53cf93b2fa8
# ╟─a30b2bd2-1410-4e8f-907f-33c73bef1c79
# ╟─c04df971-f35b-444c-8a6c-a3cf44912931
# ╟─9b1a2745-2579-4d9f-ae4c-c7e3d28328d1
# ╟─3cb9bf3c-3f63-484b-8cf0-f14c542ec72d
# ╟─9bc12f7b-0683-4db9-a643-3e29d23d329c
# ╟─125040cf-8245-46c0-bf1f-298cb0befc46
# ╟─93e68fe4-9d23-42be-bc8d-4751659af078
# ╠═c281f0e0-97d5-4f84-8d57-0c1dbf8a56bd
# ╟─f4c77aea-dc3f-4110-9c04-6876288b05ba
# ╠═aa2e0c02-db66-41e6-a3fd-c9f5b24375b7
# ╟─c043b747-5371-4a58-8ca6-78ed6b774304
# ╟─ad4372cf-a326-4fa8-8c4d-f6f3bc107892
# ╟─037687a8-c2fa-4fa6-80ca-602e64fbe15c
# ╟─0306630f-0723-4284-bf2a-f342e38aec7f
# ╠═caa20b17-9c96-4746-b797-c53ea49ce51f
# ╟─1dae88cc-036b-41f6-9844-535a5b8dc9d8
# ╟─e46fa341-bec4-4a61-9442-4c8490bd5c79
# ╟─f629e5ff-1e3a-4fc6-af1f-1afcde58abf8
# ╠═a667f215-a073-4874-886d-ae04447ae749
# ╠═e2969ff4-d52f-41f1-b58d-7f44c1691ed0
# ╟─88bb0010-1d00-41e7-9e68-9c3f51ec5c75
# ╠═f91b8212-bc00-4413-9a7d-407b95a0780a
# ╠═d313ec98-88c2-4f95-89ef-3e7ceed2b5c4
# ╠═69dd42c8-9aea-4335-8c26-4b6a9b6f64f5
# ╠═112534fc-f377-48b1-b655-3cd0f305b684
# ╠═aafb8959-2beb-4c76-b79e-b1d41d91ede8
# ╠═39722f9f-ccbe-46d6-85af-513463ebc9fa
# ╠═fb40f084-63de-4847-b7a8-184f600d319f
# ╠═4b5a1953-e054-4859-aebd-6f111133ecb2
# ╠═47233608-1d40-44fb-b35a-f5786bd8010c
# ╠═35c4d141-e5ca-44f0-8700-ddc0a4f31a71
# ╟─b2d70afa-105f-48c9-9b98-efd2cac9c627
# ╠═fa3a4a43-f0dd-4655-8f6c-d3362ec2acc8
# ╟─409462fc-884d-4864-9374-09975d97129a
# ╟─716fce5b-bb4a-4acb-b171-16800d890740
# ╠═66f59112-85f5-44c4-8309-b5215a48acdb
# ╠═4d293e55-1af0-4304-8bf6-64f33b9fc9b4
# ╠═5edd6e53-b983-45d6-8c91-62cdad350b85
# ╠═92fea346-b687-47ed-807c-0c553eddff6c
# ╠═70cdfc96-e5ba-482c-9aff-631f1b89c793
# ╟─fa9aa0a3-0ce4-4aff-bc5c-c7e0068b1426
# ╠═75cbd2d9-66a3-4878-b635-d5b48034a159
# ╠═b030272a-abe5-4bfd-bf19-c1ae5c8dc276
# ╠═454a5cec-f2e3-450d-96af-625ed4215887
# ╠═de62aa0e-4ee5-4629-8e8b-5e0a24d6dc6e
# ╠═bd706862-a663-49d5-978b-425212943e56
# ╠═ae3f1e96-9493-416f-90ff-16ee653e485d
# ╟─c2d787ab-d66a-4f1f-a639-7901b7238954
# ╠═f09e6416-2916-4ddd-8d6a-ddccadbb375a
# ╠═081a3409-ba1e-4d9d-ba6b-898dd1c8e88a
# ╟─073e7c09-2541-4208-bf08-79dca6e24edb
# ╠═ccc54e52-f188-4626-b47b-735439426072
# ╟─83683443-eeae-48c6-a822-4ea2a8ce5e24
# ╠═08bb1a53-36c4-44dc-bf0c-cd85d184bef6
