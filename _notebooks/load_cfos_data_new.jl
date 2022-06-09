### A Pluto.jl notebook ###
# v0.16.4

using Markdown
using InteractiveUtils

# ╔═╡ 55281cb0-4c8f-11ec-385b-c13fba05083f
begin
	using Revise
	using Pkg
	Pkg.activate(joinpath(@__DIR__, ".."))
	using SerotoninNetworks
end

# ╔═╡ 24d3d096-b477-4990-b854-71175a346290
SerotoninNetworks.make_mice(1)

# ╔═╡ Cell order:
# ╠═55281cb0-4c8f-11ec-385b-c13fba05083f
# ╠═24d3d096-b477-4990-b854-71175a346290
