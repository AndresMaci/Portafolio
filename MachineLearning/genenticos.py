import random
from deap import base, creator, tools, algorithms
from tabulate import tabulate
import matplotlib.pyplot as plt
import pandas as pd

# Generación de datos iniciales aleatorios

# Cursos de 6 a 11
cursos = ["9","10","11"]

# Lista de todas las materias posibles
todas_las_materias = ["Matemáticas", "Física", "Química", "Biología", "Historia", "Geografía", "Inglés", "Francés", "Arte", "Educación Física", "Música", "Ciencias"]

# Generar aleatoriamente las materias para cada curso
materias_por_curso = {}
for curso in cursos:
    num_materias = random.randint(4, 6)  # Número de materias por curso
    materias_por_curso[curso] = random.sample(todas_las_materias, num_materias)

# Generar aleatoriamente los profesores y asignarles materias
# Lista de nombres de profesores ampliada
profesores_nombres = [
    "Carlos", "Ana", "Luis", "Marta", "Elena", "Roberto","Gustavo","Carmen","Cristian"
]
# Generar aleatoriamente los profesores y asignarles materias de forma más balanceada
profesores = {profe: [] for profe in profesores_nombres}
for profe in profesores:
    materias_asignadas = random.sample(todas_las_materias, 5)
    profesores[profe] = [(materia, random.choice(cursos)) for materia in materias_asignadas]

print("\nMaterias asignadas aleatoriamente a cada profesor:")
for profe, materias in profesores.items():
    print(f"Profesor: {profe}, Materias: {materias}")

# Asignar intensidades horarias aleatorias pero razonables
intensidades_horarias = {materia: random.randint(2,4) for materia in todas_las_materias}

# Aulas disponibles
aulas = ["01", "02", "03", "04", "05"]

# Definición del horario (asumimos 5 días con 7 horas cada uno)
dias = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes"]
horas = ["08:00-09:00", "09:00-10:00", "10:00-11:00", "11:00-12:00", "12:00-13:00", "13:00-14:00", "14:00-15:00"]

# Generar combinaciones de día y hora
horarios_disponibles = [(dia, hora) for dia in dias for hora in horas]

# Algoritmo Genético con DEAP

# Crear el tipo de problema (minimización)
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)

toolbox = base.Toolbox()

# Generar individuos
def generar_individuo():
    horario = {}
    for curso, materias in materias_por_curso.items():
        for materia in materias:
            for profe, clases in profesores.items():
                if (materia, curso) in clases:
                    intensidad = intensidades_horarias[materia]
                    slots_asignados = set()
                    while len(slots_asignados) < intensidad:
                        slot = random.choice(horarios_disponibles)
                        aula = random.choice(aulas)
                        if slot not in slots_asignados:
                            if (profe, slot) not in horario.values() and (curso, slot) not in [(k[2], v) for k, v in horario.items()]:
                                horario[(profe, materia, curso, aula)] = slot
                                slots_asignados.add(slot)
    return list(horario.items())

toolbox.register("individual", tools.initIterate, creator.Individual, generar_individuo)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# Evaluación
def evaluar(individuo):
    horario = {key: value for key, value in individuo}
    conflictos = 0

    # Verificar conflictos de horario para aulas
    for aula in aulas:
        horas_aula = [value for key, value in horario.items() if key[3] == aula]
        conflictos += len(horas_aula) - len(set(horas_aula))


    # Penalizar horarios que no cumplen con la intensidad horaria
    for curso, materias in materias_por_curso.items():
        for materia in materias:
            clases_materia = [(key, value) for key, value in horario.items() if key[1] == materia and key[2] == curso]
            if len(clases_materia) != intensidades_horarias[materia]:
                conflictos += abs(len(clases_materia) - intensidades_horarias[materia])
    
    return (conflictos,)

toolbox.register("evaluate", evaluar)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutShuffleIndexes, indpb=0.05)
toolbox.register("select", tools.selTournament, tournsize=3)

# Ejecutar el algoritmo genético
def main():
    random.seed(42)
    pop = toolbox.population(n=300)
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", lambda x: sum(val[0] for val in x) / len(x))
    stats.register("min", min)
    stats.register("max", max)

    logbook = tools.Logbook()
    logbook.header = ["gen", "nevals"] + stats.fields

    pop, logbook = algorithms.eaSimple(pop, toolbox, cxpb=0.5, mutpb=0.05, ngen=100, stats=stats, halloffame=hof, verbose=True)

    return pop, stats, hof, logbook

if __name__ == "__main__":
    pop, stats, hof, logbook = main()
    
# Organizar el mejor horario por curso
mejor_horario = {key: value for key, value in hof[0]}

# Verificar y mostrar que cada curso cumple con las materias y su intensidad horaria
for curso in cursos:
    print(f"Horario para el curso {curso}:")

    # Crear un DataFrame para el horario del curso
    horario_df = pd.DataFrame(index=horas, columns=dias)

    for (profe, materia, curso_, aula), (dia, hora) in mejor_horario.items():
        if curso_ == curso:
            horario_df.at[hora, dia] = f"{materia}\n{profe}\nAula {aula}"

    # Rellenar NaN con cadenas vacías
    horario_df.fillna("", inplace=True)
    
    print(tabulate(horario_df, headers="keys", tablefmt="grid", showindex="always"))
    
    print("\nVerificación de intensidad horaria:")
    for materia in materias_por_curso[curso]:
        clases_materia = [(key, value) for key, value in mejor_horario.items() if key[1] == materia and key[2] == curso]
        intensidad_actual = len(clases_materia)
        intensidad_requerida = intensidades_horarias[materia]
        cumple = "Sí" if intensidad_actual == intensidad_requerida else "No"
        print(f"Materia: {materia}, Intensidad requerida: {intensidad_requerida}, Intensidad actual: {intensidad_actual}, Cumple: {cumple}")
    
    print("\n" + "="*80 + "\n")
    
# Organizar el mejor horario por profesor
for profe in profesores.keys():
    print(f"Horario para el profesor {profe}:")

    # Crear un DataFrame para el horario del profesor
    horario_df = pd.DataFrame(index=horas, columns=dias)

    for (profe_, materia, curso, aula), (dia, hora) in mejor_horario.items():
        if profe_ == profe:
            horario_df.at[hora, dia] = f"{materia}\nCurso {curso}\nAula {aula}"

    # Rellenar NaN con cadenas vacías
    horario_df.fillna("", inplace=True)
    
    print(tabulate(horario_df, headers="keys", tablefmt="grid", showindex="always"))
    print("\n" + "="*80 + "\n")
    
# Organizar el mejor horario por aula
for aula in aulas:
    print(f"Horario para el aula {aula}:")

    # Crear un DataFrame para el horario del aula
    horario_df = pd.DataFrame(index=horas, columns=dias)

    for (profe, materia, curso, aula_), (dia, hora) in mejor_horario.items():
        if aula_ == aula:
            horario_df.at[hora, dia] = f"{materia}\n{profe}\nCurso {curso}"

    # Rellenar NaN con cadenas vacías
    horario_df.fillna("", inplace=True)
    
    print(tabulate(horario_df, headers="keys", tablefmt="grid", showindex="always"))
    print("\n" + "="*80 + "\n")
    
# Graficar los resultados
gen = logbook.select("gen")
avg = logbook.select("avg")
min_ = logbook.select("min")
max_ = logbook.select("max")

plt.plot(gen, avg, label="Promedio")
plt.plot(gen, min_, label="Mínimo")
plt.plot(gen, max_, label="Máximo")

plt.xlabel("Generación")
plt.ylabel("Puntuación")
plt.title("Evolución de las Puntuaciones por Generación")
plt.legend(loc="best")
plt.grid(True)
plt.show()
